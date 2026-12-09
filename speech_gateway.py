"""Private WebSocket bridge from X-platform to SageMaker bidirectional STT.

Run with:
  uvicorn speech_gateway:app --host 127.0.0.1 --port 8765

Place this service on a private network. It is not a public client API.
"""
import asyncio
import hmac
import json
import os
import urllib.parse
from urllib.parse import quote

import boto3
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from aws_sdk_sagemaker_runtime_http2.client import AsyncSageMakerRuntimeHTTP2Client
from aws_sdk_sagemaker_runtime_http2.config import AsyncSageMakerRuntimeHTTP2Config
from aws_sdk_sagemaker_runtime_http2.models import (
    InvokeEndpointWithBidirectionalStreamInput,
    RequestPayloadPart,
    RequestStreamEventPayloadPart,
)
from smithy_http.aio.crt import AWSCRTHTTPClient

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

MODEL_ENDPOINTS = {
    "assemblyai-stt-3.7-realtime-agent": "SAGEMAKER_STT_37_ENDPOINT_NAME",
    "assemblyai-universal-3.6-pro-streaming": "SAGEMAKER_UNIVERSAL_36_ENDPOINT_NAME",
}


def _payload(data: bytes, data_type: str) -> RequestStreamEventPayloadPart:
    return RequestStreamEventPayloadPart(
        value=RequestPayloadPart(bytes_=data, data_type=data_type)
    )


def _authorized(websocket: WebSocket) -> bool:
    expected = os.environ.get("SPEECH_GATEWAY_TOKEN", "")
    supplied = websocket.headers.get("authorization", "")
    if not expected or not supplied.startswith("Bearer "):
        return False
    return hmac.compare_digest(supplied[7:], expected)


def _endpoint_for(model_alias: str) -> str | None:
    env_name = MODEL_ENDPOINTS.get(model_alias)
    return os.environ.get(env_name, "").strip() if env_name else None


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.websocket("/v1/streams/{model_alias}")
async def speech_stream(websocket: WebSocket, model_alias: str):
    if not _authorized(websocket):
        await websocket.close(code=4401, reason="unauthorized")
        return

    endpoint = _endpoint_for(model_alias)
    if not endpoint:
        await websocket.close(code=4404, reason="model endpoint not configured")
        return

    try:
        sample_rate = int(websocket.query_params.get("sample_rate_hz", "16000"))
    except ValueError:
        await websocket.close(code=4400, reason="invalid sample rate")
        return
    if not 8000 <= sample_rate <= 96000:
        await websocket.close(code=4400, reason="unsupported sample rate")
        return

    region = os.environ.get("AWS_REGION") or boto3.Session().region_name
    if not region:
        await websocket.close(code=4503, reason="AWS region is not configured")
        return

    await websocket.accept(subprotocol="xplatform.speech.v1")
    session = boto3.Session(region_name=region)
    credentials = session.get_credentials()
    if credentials is None:
        await websocket.send_json({
            "type": "error",
            "code": "aws_credentials_unavailable",
            "message": "Server-side AWS credentials are unavailable",
            "retryable": False,
        })
        await websocket.close(code=1011, reason="AWS credentials unavailable")
        return
    frozen = credentials.get_frozen_credentials()
    query = urllib.parse.urlencode(
        {"sample_rate": sample_rate, "encoding": "pcm_s16le"},
        quote_via=quote,
    )

    config = await AsyncSageMakerRuntimeHTTP2Config.resolve(
        region=region,
        endpoint_uri=f"https://runtime.sagemaker.{region}.amazonaws.com:8443",
        transport=AWSCRTHTTPClient(),
        aws_access_key_id=frozen.access_key,
        aws_secret_access_key=frozen.secret_key,
        aws_session_token=frozen.token,
    )

    async with AsyncSageMakerRuntimeHTTP2Client(config=config) as client:
        stream = await client.invoke_endpoint_with_bidirectional_stream(
            InvokeEndpointWithBidirectionalStreamInput(
                endpoint_name=endpoint,
                model_query_string=query,
            )
        )
        _, output = await stream.await_output()
        await websocket.send_json({"type": "session.ready"})

        async def send_audio():
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    frame = message["bytes"]
                    minimum = sample_rate * 2 * 20 // 1000
                    maximum = sample_rate * 2
                    if len(frame) < minimum or len(frame) > maximum or len(frame) % 2:
                        await websocket.send_json({
                            "type": "error",
                            "code": "invalid_audio_frame",
                            "message": "PCM frames must be 20-1000 ms, mono, signed 16-bit little-endian",
                            "retryable": False,
                        })
                        return
                    await stream.input_stream.send(_payload(frame, "BINARY"))
                elif message.get("text"):
                    try:
                        control = json.loads(message["text"])
                    except json.JSONDecodeError:
                        return
                    if control.get("type") == "audio.end":
                        await stream.input_stream.send(
                            _payload(json.dumps({"type": "Terminate"}).encode(), "UTF8")
                        )
                        return

        async def receive_events():
            while True:
                event = await output.receive()
                value = getattr(event, "value", None)
                if not hasattr(value, "bytes_"):
                    return
                message = json.loads(value.bytes_)
                event_type = message.get("type")
                if event_type == "Begin":
                    await websocket.send_json({"type": "provider.session", "provider_session_id": message.get("id")})
                elif event_type == "Turn":
                    final = bool(message.get("end_of_turn"))
                    await websocket.send_json({
                        "type": "transcript.final" if final else "transcript.partial",
                        "text": message.get("transcript", ""),
                        "end_of_turn": final,
                    })
                    if final:
                        await websocket.send_json({"type": "turn.end"})
                elif event_type == "Error":
                    await websocket.send_json({
                        "type": "error",
                        "code": str(message.get("error_code", "provider_error")),
                        "message": str(message.get("error", "Speech provider error")),
                        "retryable": False,
                    })
                elif event_type == "Termination":
                    await websocket.send_json({
                        "type": "session.closed",
                        "reason": "provider_termination",
                        "audio_duration_seconds": message.get("audio_duration_seconds"),
                    })
                    return

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(receive_events())
        try:
            done, pending = await asyncio.wait(
                {sender, receiver}, return_when=asyncio.FIRST_COMPLETED
            )
            if sender in done and not receiver.done():
                try:
                    await asyncio.wait_for(receiver, timeout=15)
                except asyncio.TimeoutError:
                    receiver.cancel()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            for task in (sender, receiver):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)
            try:
                await asyncio.wait_for(stream.close(), timeout=3)
            except Exception:
                pass


@app.exception_handler(WebSocketDisconnect)
async def websocket_disconnect_handler(_request, _exc):
    return None
