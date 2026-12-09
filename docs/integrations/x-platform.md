# X-platform integration

This document defines the integration boundary between `auraecosystem/Sagemaker` and
`auraecosystem/X-platform`. The repositories remain independently versioned and deployable.

## Responsibility boundary

- **Sagemaker repository:** deployment and lifecycle examples for SageMaker model endpoints, model-specific
  inference/streaming examples, and the AWS-side operational requirements.
- **X-platform repository:** public application API, caller authentication, request validation, session
  lifecycle, routing, rate limits, and the adapter that connects an authorized session to a SageMaker endpoint.
- **LMLM:** remains an independent intelligence and orchestration system. It may consume X-platform speech
  events through a separately configured client, but is not a runtime dependency of this repository.

## Data path

1. A client authenticates to X-platform and requests a speech session.
2. X-platform validates the caller, model selection, quotas, and requested audio format.
3. X-platform creates a session and opens a server-side SageMaker bidirectional HTTP/2 streaming connection.
4. X-platform forwards audio frames to SageMaker using the model's supported streaming protocol.
5. Partial/final transcript and turn events are normalized by X-platform and returned to the client.
6. X-platform closes the SageMaker stream and releases session resources when the client ends or the session expires.

The public X-platform API is the application boundary. SageMaker endpoint URLs, AWS credentials, IAM signing
material, and endpoint identifiers must never be sent to browsers or untrusted clients.

## Supported initial model targets

| Logical model id | SageMaker model package |
| --- | --- |
| `assemblyai-stt-3.7-realtime-agent` | STT 3.7 Realtime Agent |
| `assemblyai-universal-3.6-pro-streaming` | Universal-3.6 Pro Streaming |

The model id is a stable application alias, not an AWS Marketplace ARN. The deployment operator supplies the
model package ARN and creates the endpoint in their own AWS account. Do not hard-code account-specific ARNs,
regions, endpoint names, or credentials in this repository.

## Audio and streaming rules

- Initial contract: signed 16-bit little-endian PCM, mono audio.
- Validate sample rate and frame duration against the selected model's deployment documentation.
- Buffer short final frames where required by the model protocol; do not silently discard trailing audio.
- Preserve message ordering and apply bounded buffering/backpressure.
- Treat partial transcripts as provisional; final transcript events are authoritative.
- Handle client disconnects, endpoint errors, cancellation, stream expiry, and SageMaker's maximum stream
  duration explicitly. A reconnect creates a new backend stream/session unless a future protocol version
  specifies safe resume semantics.

## AWS runtime boundary

The X-platform adapter must use the AWS SDK's SageMaker Runtime HTTP/2 bidirectional streaming support and
the normal AWS credential provider chain with IAM/SigV4. Credentials are server-side only. Use one backend
connection per active stream, enforce concurrency limits, and close every stream in a `finally`/defer path.

Suggested deployment configuration (names are illustrative):

- `AWS_REGION`
- `SAGEMAKER_STT_37_ENDPOINT_NAME`
- `SAGEMAKER_UNIVERSAL_36_ENDPOINT_NAME`
- `SPEECH_MAX_CONCURRENT_SESSIONS`
- `SPEECH_SESSION_TTL_SECONDS`

Never commit credentials, session tokens, Marketplace subscription data, or real endpoint identifiers.

## Contract source

The public session and event contract is maintained in the X-platform repository at
`api/sagemaker-speech.openapi.yaml`. This file describes the X-platform facade, not the SageMaker
provider's private HTTP/2 wire protocol.

## Implementation status

This document establishes the integration contract and ownership boundary. It does not claim that an
X-platform server adapter, AWS endpoint, deployment, or end-to-end streaming path has already been
implemented or tested.
