# Private X-platform speech gateway

This service is the AWS-side adapter for X-platform's Node.js API. It uses the experimental SageMaker Runtime
HTTP/2 Python SDK because SageMaker bidirectional streaming is not exposed by the standard JavaScript
SageMaker Runtime client as a bidirectional operation. Keep this gateway private; X-platform is the public
application boundary.

## Install

Use Python 3.12 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r speech-gateway-requirements.txt
```

## Configure

Set these values in the private runtime environment or secret manager:

- `AWS_REGION`
- `SPEECH_GATEWAY_TOKEN` — high-entropy shared service credential; never commit it.
- `SAGEMAKER_STT_37_ENDPOINT_NAME` — deployed STT 3.7 endpoint name.
- `SAGEMAKER_UNIVERSAL_36_ENDPOINT_NAME` — deployed Universal-3.6 endpoint name.

The service uses the standard server-side boto3 credential provider chain and IAM SigV4. Its role needs permission
to invoke only the configured SageMaker endpoints. Do not place AWS credentials in X-platform or browser clients.

## Run privately

```bash
uvicorn speech_gateway:app --host 127.0.0.1 --port 8765
```

For separate hosts, bind to a private interface and restrict network access to the X-platform service. Terminate TLS
at a trusted private ingress and use WSS. Do not expose port 8765 to the public internet.

Health check: `GET /healthz`.

WebSocket: `/v1/streams/{model_alias}?sample_rate_hz=16000`, with subprotocol
`xplatform.speech.v1` and `Authorization: Bearer <SPEECH_GATEWAY_TOKEN>`.

The client sends binary signed 16-bit little-endian mono PCM frames (20-1000 ms) and a JSON
`{"type":"audio.end"}` control message. The gateway emits normalized transcript, turn, error and close events.
It does not log audio or transcript content.

## Operational constraints

- One SageMaker HTTP/2 client connection per active stream.
- Enforce endpoint capacity at X-platform and at the private service ingress.
- Keep session duration below the SageMaker bidirectional stream limit.
- Configure endpoint aliases server-side; never accept arbitrary endpoint names.
- Monitor active connections, stream failures, latency and endpoint utilization.
- The service does not create, update, or delete SageMaker endpoints.
