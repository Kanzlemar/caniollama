import httpx
import pytest
import respx
from compat_check.ollama_client import OllamaClient, OllamaError

@pytest.mark.parametrize("invalid_message", [None, "string", [1, 2, 3]])
@respx.mock
async def test_chat_crashes_on_invalid_message_type(invalid_message):
    respx.post("http://ollama.test/api/chat").mock(
        return_value=httpx.Response(200, json={"message": invalid_message})
    )
    client = OllamaClient(base_url="http://ollama.test", timeout=5.0)
    with pytest.raises(OllamaError, match="'message' must be a JSON object"):
        await client.chat("test-model", messages=[])
