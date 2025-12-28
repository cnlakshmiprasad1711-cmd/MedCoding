import os
import asyncio
from services.llm_service import GeminiProvider


async def main():
    api_key = os.environ.get('GEMINI_API_KEY')
    model = os.environ.get('GEMINI_MODEL', 'gemini-medium')
    if not api_key:
        try:
            from backend.config.settings import settings
            api_key = settings.GEMINI_API_KEY
            model = getattr(settings, 'GEMINI_MODEL', model)
        except Exception:
            pass
    print('GEMINI_API_KEY set:', bool(api_key))

    provider = GeminiProvider(api_key=api_key, model=model)
    # Wait briefly in case provider uses async init later
    try:
        result = await provider.generate('Say hello in one sentence.', temperature=0.0)
        print('Generate result:', result)
    except Exception as e:
        print('Generate failed:', repr(e))


if __name__ == '__main__':
    asyncio.run(main())
