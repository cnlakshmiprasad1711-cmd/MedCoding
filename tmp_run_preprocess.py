import asyncio
from services.preprocessing import preprocessing_service
from pathlib import Path
text = Path('..').joinpath('data','sample_ehr_note.txt').read_text(encoding='utf-8')
res = asyncio.run(preprocessing_service.preprocess(text))
import json
print(json.dumps(res, indent=2))
