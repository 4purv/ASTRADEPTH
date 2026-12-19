"""Read local-only configuration. Never return credentials to the browser."""
import json
import os
from .config import DATA


def setting(name, default=''):
    if name in os.environ:
        return os.environ[name]
    path=DATA/'settings.local.json'
    if not path.exists():return default
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig')).get(name,default)
        if not isinstance(value,str):raise ValueError()
        return value.strip()
    except (OSError,ValueError,AttributeError):
        raise ValueError('Invalid local settings file. Use the supplied settings.example.json format.') from None


def capabilities():
    return dict(opentopography_configured=bool(setting('OPENTOPOGRAPHY_API_KEY')),
                default_dem_provider=setting('ASTRA_DEM_PROVIDER','auto'),
                chat_provider='remote',
                chat_configured=all(bool(setting(k)) for k in ('ASTRA_LLM_ENDPOINT','ASTRA_LLM_API_KEY','ASTRA_LLM_MODEL')),
                chat_privacy='Questions, conversation history and selected report facts are sent to your configured remote LLM when you ask. Images, coordinates and API keys are not included in the prompt.')
