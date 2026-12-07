# MiniMax Native API Research

This document details the MiniMax native API (`/v1/text/chatcompletion_v2`) schema, its differences from the OpenAI-compatible endpoint, and the complete list of MiniMax API surfaces.

## 1. Native chatcompletion_v2 Request Schema

**Endpoint:** `POST /v1/text/chatcompletion_v2`
**Base URL:** `https://api.minimax.io` (Global) or `https://api.minimaxi.com` (China)

### Required Fields
- `model` (string): The model ID (e.g., `MiniMax-M4`, `MiniMax-M3.1-Flash`, `MiniMax-M3`).
- `messages` (array of `Message`): The conversation history.

### Optional Fields
- `stream` (boolean): Whether to enable streaming. Defaults to `false`.
- `max_completion_tokens` (integer): Maximum number of tokens allowed in the generated output. (Note: `max_tokens` is deprecated in favor of this).
- `temperature` (number): Controls randomness. Range (0, 1].
- `top_p` (number): Sampling strategy. Range (0, 1]. Defaults to `0.95`.
- `tool_choice` (string): Controls tool usage. Currently only supports `"auto"`.
- `tools` (array of `Tool`): List of available function tools.
- `response_format` (object): Specifies output format (e.g., `json_schema`).
- `stream_options` (object): Options for streaming (e.g., `include_usage`).
- `mask_sensitive_info` (boolean): Masks private information in the output.

### Message Object
- `role` (string): `"system"`, `"user"`, `"assistant"`, or `"tool"`.
- `name` (string, optional): Name of the sender.
- `content` (string or array):
    - If array, items must be one of:
        - `{ "type": "text", "text": "string" }`
        - `{ "type": "image_url", "image_url": { "url": "string" } }`

### Tool Object
- `type` (string): Must be `"function"`.
- `function` (object):
    - `name` (string): Function name.
    - `description` (string): Description of the function.
    - `parameters` (object): JSON Schema for the function parameters.

## 2. Response Schema

### Non-streaming
- `id` (string): Unique ID.
- `object` (string): `"chat.completion"`.
- `created` (integer): Unix timestamp.
- `model` (string): Model ID.
- `choices` (array):
    - `finish_reason` (string): `"stop"`, `"length"`, or `"tool_calls"`.
    - `index` (integer): Choice index.
    - `message` (object):
        - `role` (string): `"assistant"`.
        - `content` (string): The text reply.
        - `tool_calls` (array, optional):
            - `id` (string): Tool call ID.
            - `type` (string): `"function"`.
            - `function` (object):
                - `name` (string): Function name.
                - `arguments` (string): JSON string of arguments.
- `usage` (object): Token statistics.
- `base_resp` (object): `status_code` and `status_msg` (e.g., error 1004 for auth failure).

### Streaming
- **Event Names:** The SSE stream does not use custom event names; each event is a JSON object in a `data:` field.
- **Chunk Shape:**
    - `object`: `"chat.completion.chunk"` for intermediate chunks.
    - `choices[0].delta`: Contains partial `content`, `reasoning_content`, or `role`.
    - `finish_reason`: Present in the final chunk.
    - The final chunk might have `object: "chat.completion"` and include `usage`.

## 3. Tool Call Format: Native vs OpenAI-compat

The native tool call format is virtually identical to the OpenAI-compatible one:
- **Request:** Both use `tools: [{ type: "function", function: { name, description, parameters } }]`.
- **Response:** Both use `tool_calls: [{ id, type: "function", function: { name, arguments } }]`.
- **Differences:**
    - **Base URLs:** Native uses `/v1/text/chatcompletion_v2`, while OpenAI-compat uses `/v1/chat/completions`.
    - **Thinking/Reasoning:** The OpenAI-compat endpoint supports `thinking` and `reasoning_effort` fields, which are not part of the native `chatcompletion_v2` spec.
    - **Multimodal:** The OpenAI-compat endpoint explicitly supports `video_url` in content parts, whereas the native spec currently lists `text` and `image_url` in its OpenAPI definition.

## 4. Other MiniMax API Surfaces

MiniMax provides several protocol-compatibilities and specialized endpoints:

- **Chat Native:** `POST /v1/text/chatcompletion_v2`
- **Chat OpenAI-compat:** `POST /v1/chat/completions`
- **Responses API:** `POST /v1/responses` (Supports `input` as a string or array, plus `reasoning: { effort }`)
- **Anthropic-compat:** `POST /anthropic/v1/messages` (Uses Anthropic's message schema, including `thinking` blocks in responses)
- **Video Generation:**
    - Create Task: `POST /v1/video/generation/v2/create`
    - Query Task: `POST /v1/video/generation/v2/query`
    - List/Cancel: `POST /v1/video/generation/v2/list` and `POST /v1/video/generation/v2/delete`
- **Image Generation:**
    - Text-to-Image: `POST /v1/image_generation/generations` (Note: `h3` models use `/v1/image/generation/h3/generations`)
    - Image Edit: `POST /v1/image_generation/edits`
- **Speech (TTS/STT):**
    - Synchronous TTS: `POST /v1/tts/speech` (or WebSocket)
    - Asynchronous TTS: `POST /v1/tts/speech_async`
    - Speech-to-Text: `POST /v1/speech_to_text`
- **Music Generation:** `POST /v1/music_generation`
- **File Management:** `POST /v1/files/upload`, `GET /v1/files`, `DELETE /v1/files/{file_id}`

## 5. Base URLs and Auth

- **Global (International):** `https://api.minimax.io`
- **China:** `https://api.minimaxi.com`
- **Authentication:** Bearer Token
    - Header: `Authorization: Bearer <API_KEY>`
    - Keys are managed at `https://platform.minimax.io/user-center/basic-information/interface-key` (Global) or `https://platform.minimaxi.com` (China).
    - **Note:** Keys are region-specific. A key from the China platform will not work with the Global endpoint and vice versa.

## 6. Error Format

Errors are typically returned in the `base_resp` object for successful HTTP 200 responses, or via standard HTTP status codes:
- `base_resp.status_code`: `0` for success. Common errors:
    - `1004`: Authentication failed.
    - `1008`: Insufficient balance.
    - `1039`: Token limit exceeded.
    - `2013`: Invalid parameters.
- **Anthropic-compat Error Schema:** `{ type: "error", request_id: string, error: { type: string, message: string } }`

## 7. Sources

1. [MiniMax Text Generation (Native V2)](https://platform.minimax.io/docs/api-reference/chat-completion-v2)
2. [MiniMax API Overview](https://platform.minimax.io/docs/api-reference/api-overview.md)
3. [MiniMax OpenAI SDK Guide](https://platform.minimax.io/docs/api-reference/text-openai-api.md)
4. [MiniMax Responses API](https://platform.minimax.io/docs/api-reference/responses-create.md)
5. [MiniMax Anthropic API](https://platform.minimax.io/docs/api-reference/text-chat-anthropic.md)
6. [MiniMax Error Codes](https://platform.minimax.io/docs/api-reference/errorcode.md)
7. [MiniMax Regional API Setup (China vs Global)](https://platform.minimaxi.com/docs/guides/quickstart-preparation)
