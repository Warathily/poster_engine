"""Record real upstream evidence without emitting credentials or model reasoning."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from poster_downloader.core import Store, Network, DEFAULT_DATA_DIR
from poster_downloader.sources import Providers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--title', default='极速车王')
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[2] / 'outputs' / 'poster_downloader_evidence'
    store = Store(DEFAULT_DATA_DIR)

    class RecordingNetwork(Network):
        def json(self, method, url, **kwargs):
            result = super().json(method, url, **kwargs)
            if url == 'https://api.deepseek.com/chat/completions':
                summary = {'finish_reason': result['choices'][0]['finish_reason'],
                           'content': result['choices'][0]['message']['content'], 'usage': result.get('usage')}
                (out/'alias-model-response.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
            return result

    result = Providers(RecordingNetwork(store.config())).resolve_aliases(args.title)
    (out/'alias-live.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'input': args.title, 'aliases': result['aliases'], 'evidence_pages': len(result['evidence']), 'warnings': result['warnings']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
