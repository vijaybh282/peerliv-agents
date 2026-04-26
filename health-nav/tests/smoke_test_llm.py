from app.services.llm import get_llm
from app.config import settings

print("ENDPOINT:", settings.azure_openai_endpoint)
print("DEPLOYMENT:", settings.azure_openai_deployment)
print("API_VERSION:", settings.azure_openai_api_version)

llm = get_llm()
result = llm.invoke("Say hello in one short sentence.")
print(result.content)