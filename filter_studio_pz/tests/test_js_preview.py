"""前端快算（拖拽预览）与后端 /api/synthesize 的数值一致性。

从 pzsyn/static/index.html 的 /*MATH-BEGIN*/../*MATH-END*/ 块提取纯函数，
在 node 里对 5 组配置（含复零点、带损耗、深阻带）与后端逐点对比，
要求 max|Δ| < 1e-6 dB。node 或服务不可用时跳过。
"""
import json
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

import pytest

HTML = Path(__file__).resolve().parent.parent / "pzsyn" / "static" / "index.html"
BASE = "http://127.0.0.1:8770"
NODE = shutil.which("node")

CASES = [
    ("all-pole n5", dict(order=5, rl_db=22, f0_ghz=1.91, bw_mhz=56, qu=0,
                         span_bw=4, points=401, zeros=[])),
    ("real TZ n5", dict(order=5, rl_db=22, f0_ghz=1.91, bw_mhz=56, qu=0,
                        span_bw=4, points=401,
                        zeros=[[2.5, 0], [-2.5, 0]])),
    ("complex TZ + loss n5", dict(order=5, rl_db=22, f0_ghz=1.91, bw_mhz=56,
                                  qu=1000, span_bw=4, points=401,
                                  zeros=[[2.5, 0], [-2.5, 0], [1.8, 0.7]])),
    ("n7 multi TZ", dict(order=7, rl_db=20, f0_ghz=2.4, bw_mhz=80, qu=0,
                         span_bw=6, points=401,
                         zeros=[[2.0, 0], [-2.0, 0], [3.5, 0], [-3.5, 0],
                                [2.8, 0.5]])),
    ("n9 deep TZ + loss", dict(order=9, rl_db=22, f0_ghz=1.91, bw_mhz=56,
                               qu=800, span_bw=8, points=401,
                               zeros=[[2.5, 0], [-2.5, 0], [4.2, 0], [-4.2, 0],
                                      [2.2, 0.6]])),
]


def _http(path, body=None):
    req = urllib.request.Request(
        BASE + path, method="POST" if body else "GET",
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"})
    # 本机直连，绕过系统代理
    return json.loads(urllib.request.build_opener(
        urllib.request.ProxyHandler({})).open(req, timeout=30).read())


NODE_SCRIPT = r"""
// node -e 模式：-- 之后的附加参数从 argv[1] 开始
const { localSynthCurves } = require(process.argv[1]);
const cases = JSON.parse(process.argv[2]);
const out = [];
for (const t of cases) {
  const zsExp = [];
  for (const [re, im] of t.zeros) {
    zsExp.push({ re, im });
    if (im) zsExp.push({ re, im: -im });
  }
  const fbw = t.bw_mhz / 1000 / t.f0_ghz;
  let local;
  try {
    local = localSynthCurves(t.order, t.rl_db, t.qu, t.span_bw, zsExp,
                             t.f0_ghz, fbw, t.points);
  } catch (e) { out.push({ name: t.name, error: e.message }); continue; }
  out.push({ name: t.name, freq: local.freq,
             s21: local.s21db, s11: local.s11db });
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node 不可用")
def test_js_preview_matches_server():
    try:
        assert _http("/api/health")["ok"] is True
    except Exception:
        pytest.skip("PZ Studio 服务未运行（8770）")

    src = HTML.read_text(encoding="utf-8")
    m = re.search(r"/\*MATH-BEGIN\*/(.*?)/\*MATH-END\*/", src, re.S)
    assert m, "index.html 缺少 MATH 标记块"
    tmp = HTML.parent / "_js_math_check.js"
    tmp.write_text(m.group(1) + "\nmodule.exports = { localSynthCurves };\n",
                   encoding="utf-8")
    try:
        payload = [{"name": n, **c} for n, c in CASES]
        r = subprocess.run(
            [NODE, "-e", NODE_SCRIPT, "--", str(tmp), json.dumps(payload)],
            capture_output=True, text=True, timeout=60, check=True)
        results = json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        tmp.unlink(missing_ok=True)

    for t, res in zip(CASES, results):
        assert "error" not in res, f"{res['name']}: {res['error']}"
        name, body = res["name"], json.loads(json.dumps(t[1]))
        # 服务端要求复零点带共轭伙伴（与前端 tzPairsExpanded 相同）
        zs = []
        for zre, zim in body["zeros"]:
            zs.append([zre, zim])
            if zim:
                zs.append([zre, -zim])
        body["zeros"] = zs
        j = _http("/api/synthesize", body)
        assert j["ok"] is True, j.get("error")
        F = j["curves"]["freq_ghz"]
        assert len(F) == len(res["freq"]), "点数不一致"
        for key, arr in (("s21_db", res["s21"]), ("s11_db", res["s11"])):
            worst = max(abs(a - b) for a, b in zip(j["curves"][key], arr))
            assert worst < 1e-6, f"{name} {key}: max|Δ|={worst:.3e} dB"
