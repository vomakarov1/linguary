"""Offline notices for the pinned pronunciation data shipped with the application."""

from hashlib import sha256
from importlib import resources

from linguary.adapters.pronunciation.source import SNAPSHOT, SOURCE_VERSION

_NOTICE_HASHES = {
    'NOTICE.md': '571f21f089f80dae8f52fc094aa7c1c243f82d99bcd12cbddc6ccd9e7e934837',
    'LICENSES.txt': 'a35bc160da1df57dd79594315bdc9c54ce5bccc264037a55118891c5fa32a5bc',
}


def load_pronunciation_source_notices() -> str:
    """Return only the known snapshot's complete, verified notices."""
    directory = resources.files('linguary.adapters.pronunciation').joinpath('data', SNAPSHOT)
    texts = []
    for name, digest in _NOTICE_HASHES.items():
        content = directory.joinpath(name).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError('invalid pronunciation source notices')
        texts.append(content.decode('utf-8'))
    return (
        f'Источники транскрипций: Wiktionary (Kaikki) / ipa-dict\nВерсия: {SOURCE_VERSION}\n\n'
        + '\n\n'.join(texts)
    )
