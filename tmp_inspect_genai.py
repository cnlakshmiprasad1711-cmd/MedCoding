import google
import importlib
import sys
try:
    import google.generativeai as genai
except Exception as e:
    print('Import failed:', e)
    raise

print('genai module:', genai)
print('dir(genai):')
print('\n'.join(dir(genai)))
print('hasattr generate:', hasattr(genai, 'generate'))
print('hasattr models:', hasattr(genai, 'models'))
print('hasattr client:', hasattr(genai, 'client'))
print('genai.__version__:', getattr(genai, '__version__', 'n/a'))
import inspect
print('\nSignature of generate_text:')
try:
    print(inspect.signature(genai.generate_text))
except Exception as e:
    print('Could not get signature:', e)

print('\nSignature of generative_models.get_model:')
try:
    print(inspect.signature(genai.generative_models.get_model))
except Exception as e:
    print('Could not get signature:', e)
