"""Assemble a local application runtime from explicitly supplied installed files."""
import argparse
import importlib.metadata
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python-root', type=Path, required=True)
    parser.add_argument('--socks-site', type=Path, required=True)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[1]
    destination = bundle/'runtime'
    source = args.python_root.resolve(strict=True)
    if destination.exists():
        raise RuntimeError('runtime 已存在，请先检查，不覆盖已有运行时')
    destination.mkdir()
    for name in ('python.exe','pythonw.exe','python3.dll','python312.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt'):
        shutil.copy2(source/name,destination/name)
    shutil.copytree(source/'DLLs',destination/'DLLs')
    shutil.copytree(source/'Lib',destination/'Lib',ignore=shutil.ignore_patterns('site-packages','__pycache__'))
    packages = destination/'Lib'/'site-packages'
    packages.mkdir(exist_ok=True)
    versions = {}

    def copy_distribution(distribution):
        base = Path(distribution.locate_file('')).resolve()
        for relative in distribution.files or []:
            file = Path(distribution.locate_file(relative)).resolve()
            if not file.is_relative_to(base) or '__pycache__' in file.parts or not file.is_file():
                continue
            target = packages/file.relative_to(base)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(file,target)
        versions[distribution.metadata['Name']] = distribution.version

    for name in ('requests','Pillow','charset_normalizer','idna','urllib3','certifi'):
        copy_distribution(importlib.metadata.distribution(name))
    socks = next(d for d in importlib.metadata.distributions(path=[str(args.socks_site)]) if d.metadata['Name']=='PySocks')
    copy_distribution(socks)
    (destination/'python312._pth').write_text('.\nLib\nDLLs\nLib\\site-packages\n..\n',encoding='utf-8')
    (bundle/'runtime-packages.json').write_text(json.dumps(versions,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'runtime':str(destination),'packages':versions},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
