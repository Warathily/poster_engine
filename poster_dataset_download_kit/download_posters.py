"""Download the exact URLs in manifest.json. Does not bypass access restrictions."""
from pathlib import Path
import json, csv, hashlib, io, time, zipfile, sys
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'dataset'
MAX_BYTES = 40 * 1024 * 1024
FORMATS = {'JPEG':'.jpg', 'PNG':'.png', 'WEBP':'.webp', 'GIF':'.gif', 'TIFF':'.tiff'}

def inspect(data):
    with Image.open(io.BytesIO(data)) as img:
        fmt, (w,h) = img.format, img.size
        img.verify()
    with Image.open(io.BytesIO(data)) as img:
        img.load()
    if fmt not in FORMATS or min(w,h) < 200:
        raise ValueError(f'Unsupported format or too small: {fmt}, {w}x{h}')
    return FORMATS[fmt], w, h

def fetch(url):
    for attempt in range(3):
        try:
            req = Request(url, headers={'User-Agent':'PosterTestDataset/1.0 (local visual research)', 'Accept':'image/*'})
            with urlopen(req, timeout=30) as resp:
                data = resp.read(MAX_BYTES + 1)
                if len(data) > MAX_BYTES:
                    raise ValueError('Image exceeds 40 MiB limit')
                return data, resp.geturl()
        except HTTPError as e:
            if e.code in (401,403,404,410,429) or attempt == 2:
                raise
        except (OSError, TimeoutError):
            if attempt == 2: raise
        time.sleep(2 ** attempt)

def main():
    rows = json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    OUT.mkdir(exist_ok=True)
    results, files, seen = [], [], set()
    for row in rows:
        rec = dict(row)
        folder = OUT / row['category']; folder.mkdir(exist_ok=True)
        stem = row['id'] + '_' + row['slug']
        try:
            # Reuse previously downloaded, decodable files to resume interrupted work.
            local = sorted(folder.glob(stem+'.*'))
            if local:
                data = local[0].read_bytes(); final_url = 'local cached file; see image_url'
                try: ext,w,h = inspect(data)
                except Exception: local=[]
            if not local:
                data, final_url = fetch(row['image_url']); ext,w,h = inspect(data)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen: raise ValueError('Exact duplicate of earlier image')
            path = folder / (stem+ext); path.write_bytes(data)
            seen.add(digest); files.append(path)
            rec.update(download_status='downloaded',relative_path=path.relative_to(OUT).as_posix(),width=w,height=h,bytes=len(data),sha256=digest,final_url=final_url,aspect_ratio=round(w/h,4),review_note='Check poster identity, completeness, borders and watermark manually')
            print(f"[{row['id']}/30] OK {row['title_zh']} {w}x{h}",flush=True)
        except Exception as exc:
            rec.update(download_status='failed',error=str(exc))
            print(f"[{row['id']}/30] FAIL {row['title_zh']}: {exc}",flush=True)
        results.append(rec); time.sleep(.5)
    report=OUT/'download_report.json'; report.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=list(dict.fromkeys(k for row in results for k in row))
    report_csv=OUT/'download_report.csv'
    with report_csv.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(results)
    name='poster_dataset_30.zip' if len(files)==30 else f'poster_dataset_PARTIAL_{len(files)}_of_30.zip'
    target=ROOT/name
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for path in files+[report,report_csv]: z.write(path,path.relative_to(OUT).as_posix())
        for n in ['manifest.json','manifest.csv','README.md']: z.write(ROOT/n,n)
    print(f'Validated {len(files)}/30 unique decodable images. ZIP: {target}',flush=True)
    return 0 if len(files)==30 else 1

if __name__=='__main__': sys.exit(main())
