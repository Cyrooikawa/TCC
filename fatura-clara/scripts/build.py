"""Gera public/index.html (PWA) a partir de src/app.html (o mesmo arquivo publicado como Artifact)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
app = (ROOT / "src" / "app.html").read_text(encoding="utf-8")

head = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#0E7C66">
<meta name="description" content="Importe faturas de cartão, categorize gastos e exporte para Excel.">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icons/icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="icons/icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="default">
<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>
</head>
<body>
"""

sw = """
<script>
if ('serviceWorker' in navigator && location.protocol !== 'file:') {
  window.addEventListener('load', () => navigator.serviceWorker.register('sw.js').catch(() => {}));
}
</script>
</body>
</html>
"""

out = ROOT / "public" / "index.html"
out.write_text(head + app + sw, encoding="utf-8")
print(f"ok: {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")
