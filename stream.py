import asyncio
import contextlib
import json
import sys
import time
import urllib.parse
import wave

import boto3
from aws_sdk_sagemaker_runtime_http2.client import AsyncSageMakerRuntimeHTTP2Client
from aws_sdk_sagemaker_runtime_http2.config import AsyncSageMakerRuntimeHTTP2Config
from aws_sdk_sagemaker_runtime_http2.models import (
    InvokeEndpointWithBidirectionalStreamInput,
    RequestPayloadPart,
    RequestStreamEventPayloadPart,
)
from smithy_http.aio.crt import AWSCRTHTTPClient

FRAME_MS = 50  # each audio message holds 20-1000 ms of audio


def payload(data, data_type):
    return RequestStreamEventPayloadPart(value=RequestPayloadPart(bytes_=data, data_type=data_type))


def quiet_sdk_close(loop, context):
    # After the server ends a stream, the SDK still tries to close the
    # request body in the background, which fails harmlessly.
    if "HTTP_STREAM_HAS_COMPLETED" not in str(context.get("exception", "")):
        loop.default_exception_handler(context)


async def main(endpoint, path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, "need 16-bit mono PCM"
        pcm, sample_rate = w.readframes(w.getnframes()), w.getframerate()

    session = boto3.Session()
    creds = session.get_credentials().get_frozen_credentials()
    region = session.region_name
    config = await AsyncSageMakerRuntimeHTTP2Config.resolve(
        region=region,
        # The bidirectional streaming runtime listens on port 8443.
        endpoint_uri=f"https://runtime.sagemaker.{region}.amazonaws.com:8443",
        transport=AWSCRTHTTPClient(),
        aws_access_key_id=creds.access_key,
        aws_secret_access_key=creds.secret_key,
        aws_session_token=creds.token,
    )
    query = urllib.parse.urlencode(
        {"sample_rate": sample_rate, "encoding": "pcm_s16le"},
        quote_via=urllib.parse.quote,  # SageMaker rejects "+" for a space
    )
    asyncio.get_running_loop().set_exception_handler(quiet_sdk_close)

    # One client (one HTTP/2 connection) per stream.
    async with AsyncSageMakerRuntimeHTTP2Client(config=config) as client:
        stream = await client.invoke_endpoint_with_bidirectional_stream(
            InvokeEndpointWithBidirectionalStreamInput(endpoint_name=endpoint, model_query_string=query)
        )

        async def send():
            frame = sample_rate * 2 * FRAME_MS // 1000
            start = time.monotonic()
            for i, offset in enumerate(range(0, len(pcm), frame)):
                await stream.input_stream.send(payload(pcm[offset:offset + frame], "BINARY"))
                await asyncio.sleep(max(0, start + (i + 1) * FRAME_MS / 1000 - time.monotonic()))
            await stream.input_stream.send(payload(json.dumps({"type": "Terminate"}).encode(), "UTF8"))

        sender = asyncio.create_task(send())
        _, output = await stream.await_output()
        try:
            while True:
                # Once all audio is sent, wait at most 10 s for Termination.
                timeout = 10 if sender.done() else None
                try:
                    event = await asyncio.wait_for(output.receive(), timeout)
                except Exception as e:
                    # SageMaker reports the stream closing as a ModelStreamError.
                    print(f"Stream closed: {type(e).__name__}")
                    break
                value = getattr(event, "value", None)
                if not hasattr(value, "bytes_"):
                    break
                message = json.loads(value.bytes_)
                if message["type"] == "Begin":
                    print(f"Session {message['id']}")
                elif message["type"] == "Turn":
                    label = "final  " if message["end_of_turn"] else "partial"
                    print(f"{label} {message['transcript']}")
                elif message["type"] == "Error":
                    print(f"Error {message['error_code']}: {message['error']}")
                elif message["type"] == "Termination":
                    print(f"Done: {message['audio_duration_seconds']} s of audio")
                    break
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(stream.close(), 2)


asyncio.run(main(sys.argv[1], sys.argv[2]))
