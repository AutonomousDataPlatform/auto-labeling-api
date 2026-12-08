#!/usr/bin/env python3
"""실행 코드가 실제로 쓰는 외부 패키지와 그 의존 패키지의 라이선스를 모아 점검한다.

점검할 실행 환경의 파이썬으로 실행한다. 설치된 패키지의 메타데이터만 읽으므로 네트워크가 필요 없다.
  모델 서버·웹 UI (bigdata 환경):
    python tools/license_inventory.py --entry fastapi/server.py --entry streamlit/ui.py --md out.md --csv out.csv
  차선 서버 (bigdata_clrnet 환경):
    python tools/license_inventory.py --entry LaneDetection/server.py --md lane.md --csv lane.csv

동작
  1. --entry 파일에서 시작해 저장소 안의 모듈을 따라가며 import 문을 모은다(AST, 실행하지 않음).
  2. 표준 라이브러리와 저장소 안 모듈을 빼고, 남은 최상위 모듈을 설치 배포판(distribution)에 대응시킨다.
  3. 배포판의 Requires-Dist를 따라 실행 시 필요한 의존 패키지까지 모은다(extra 전용 의존성은 제외).
  4. 라이선스(License-Expression > 분류자 > License 필드)를 읽어 분류하고 정책에 맞는지 판정한다.

정책 (저장소 라이선스 AGPL-3.0 기준)
  허용형(MIT, BSD, Apache 등)          OK
  약한 카피레프트(LGPL, MPL 등)         OK  수정하지 않은 별도 라이브러리로만 사용
  강한 카피레프트(GPL, AGPL)            허용 목록(--allow, 기본 ultralytics 계열)만 OK, 나머지는 FAIL
  독점(무상 재배포 EULA 등)·미확인      REVIEW  사람이 조건을 확인
FAIL이 하나라도 있으면 종료 코드 1을 돌려준다.
"""
import argparse
import ast
import collections
import csv
import importlib.metadata as md
import os
import re
import sys

try:
    from packaging.requirements import Requirement
except ImportError:                      # packaging이 없으면 marker는 평가하지 않고 이름만 쓴다
    Requirement = None

DEFAULT_ALLOW = ["ultralytics", "ultralytics-thop"]   # 저장소 전체를 AGPL-3.0으로 배포해 조건을 지킨다

# import 이름과 배포판 이름이 다른 흔한 경우
MODULE_ALIAS = {"cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml", "sklearn": "scikit-learn",
                "skimage": "scikit-image", "mmcv": "mmcv-full"}

CATEGORY_ORDER = ["permissive", "weak-copyleft", "strong-copyleft", "proprietary", "unknown"]
CATEGORY_KO = {"permissive": "허용형", "weak-copyleft": "약한 카피레프트", "strong-copyleft": "강한 카피레프트",
               "proprietary": "독점(무상 사용·재배포 조건)", "unknown": "미확인"}

# 분류자·License 필드에 나오는 표현 -> 짧은 이름
CLASSIFIER_MAP = [
    (r"GNU Affero General Public License v3", "AGPL-3.0"),
    (r"GNU Lesser General Public License v3", "LGPL-3.0"),
    (r"GNU Lesser General Public License v2", "LGPL-2.1"),
    (r"GNU Library or Lesser General Public License", "LGPL"),
    (r"GNU General Public License v3", "GPL-3.0"),
    (r"GNU General Public License v2", "GPL-2.0"),
    (r"GNU General Public License", "GPL"),
    (r"Mozilla Public License 2\.0", "MPL-2.0"),
    (r"Mozilla Public License", "MPL"),
    (r"Eclipse Public License", "EPL"),
    (r"Apache Software License|Apache License", "Apache-2.0"),
    (r"BSD", "BSD"),
    (r"MIT License|MIT", "MIT"),
    (r"ISC License", "ISC"),
    (r"Python Software Foundation License", "PSF-2.0"),
    (r"zlib/libpng", "Zlib"),
    (r"Historical Permission Notice and Disclaimer", "HPND"),
    (r"The Unlicense", "Unlicense"),
    (r"Public Domain", "Public-Domain"),
    (r"CC0", "CC0-1.0"),
    (r"Boost Software License", "BSL-1.0"),
    (r"Other/Proprietary License", "Proprietary"),
]


def norm_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


# --------------------------------------------------------------------------
# 1. 실행 코드의 import 수집
# --------------------------------------------------------------------------

def local_module_path(name, search_dirs):
    """저장소 안 모듈이면 파일 경로(패키지면 __init__.py)를 돌려준다."""
    parts = name.split(".")
    for d in search_dirs:
        base = os.path.join(d, *parts)
        if os.path.isfile(base + ".py"):
            return base + ".py"
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py")
    return None


def collect_imports(entries):
    """entry 파일에서 시작해 저장소 안 모듈을 따라가며 외부 최상위 모듈 이름을 모은다."""
    external = collections.defaultdict(set)      # 최상위 모듈 -> 처음 import한 파일들
    seen, todo = set(), [os.path.abspath(e) for e in entries]
    roots = {os.path.dirname(os.path.abspath(e)) for e in entries}
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        here = os.path.dirname(path)
        try:
            tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        except (SyntaxError, UnicodeDecodeError) as e:
            print("건너뜀(파싱 실패): %s (%s)" % (path, e), file=sys.stderr)
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:                    # 상대 import: 같은 패키지 안
                    base = here
                    for _ in range(node.level - 1):
                        base = os.path.dirname(base)
                    mod = node.module.split(".") if node.module else []
                    cands = [os.path.join(base, *mod)] + ([os.path.join(base, *mod, a.name) for a in node.names])
                    for c in cands:
                        for p in (c + ".py", os.path.join(c, "__init__.py")):
                            if os.path.isfile(p):
                                todo.append(p)
                    continue
                names = [node.module] + ["%s.%s" % (node.module, a.name) for a in node.names]
            for name in names:
                if not name:
                    continue
                p = local_module_path(name, [here] + sorted(roots))
                if p:
                    todo.append(p)
                    # 패키지 경로의 중간 패키지(__init__.py)도 실행되므로 같이 본다
                    parts = name.split(".")
                    for k in range(1, len(parts)):
                        q = local_module_path(".".join(parts[:k]), [here] + sorted(roots))
                        if q:
                            todo.append(q)
                    continue
                top = name.split(".")[0]
                if top in sys.stdlib_module_names or local_module_path(top, [here] + sorted(roots)):
                    continue
                external[top].add(os.path.relpath(path))
    return external, seen


# --------------------------------------------------------------------------
# 2·3. 배포판 대응과 실행 의존성
# --------------------------------------------------------------------------

def installed():
    dists = {}
    for d in md.distributions():
        name = d.metadata.get("Name")
        if name:
            dists.setdefault(norm_name(name), d)
    return dists


def requirement_names(dist):
    """실행에 필요한 의존 패키지 이름. extra 전용과 현재 환경에 해당하지 않는 marker는 뺀다."""
    out = []
    for r in dist.requires or []:
        if Requirement is None:
            if "extra ==" in r:
                continue
            out.append(norm_name(re.split(r"[ ;<>=!~\[(]", r, 1)[0]))
            continue
        req = Requirement(r)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        out.append(norm_name(req.name))
    return out


def closure(top_dists, dists):
    via = {}                                   # 패키지 -> 끌어온 패키지(직접 사용은 "직접")
    todo = [(n, "직접") for n in top_dists]
    while todo:
        n, parent = todo.pop()
        if n in via or n not in dists:
            continue
        via[n] = parent
        todo.extend((m, n) for m in requirement_names(dists[n]))
    return via


# --------------------------------------------------------------------------
# 4. 라이선스 판정
# --------------------------------------------------------------------------

def license_of(dist):
    meta = dist.metadata
    expr = meta.get("License-Expression")
    if expr:
        return expr.strip(), "License-Expression"
    cls = [c for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    names = []
    for c in cls:
        for pat, short in CLASSIFIER_MAP:
            if re.search(pat, c):
                names.append(short)
                break
    names = [n for n in dict.fromkeys(names) if not (n == "BSD" and any(x.startswith("BSD-") for x in names))]
    if names and names != ["Proprietary"]:
        return " OR ".join(names), "Classifier"
    field = (meta.get("License") or "").strip()
    if field and field.upper() != "UNKNOWN":
        first = field.splitlines()[0].strip()
        if len(field) <= 80 and "\n" not in field:
            return first, "License"
        for pat, short in CLASSIFIER_MAP:            # 전문(全文)이 들어 있는 경우 첫 부분으로 판단
            if re.search(pat, field[:400]):
                return short, "License(전문)"
        if re.search(r"Permission is hereby granted, free of charge", field):
            return "MIT", "License(전문)"
        if re.search(r"Redistribution and use in source and binary forms", field):
            return "BSD", "License(전문)"
        return first[:60], "License"
    if names:
        return " OR ".join(names), "Classifier"
    return "UNKNOWN", "-"


def category_of(lic):
    """SPDX 비슷한 식을 분류한다. OR는 가장 느슨한 것, AND는 가장 엄격한 것을 고른다."""
    def one(t):
        u = t.upper()
        if "AGPL" in u or re.search(r"(^|[^L])GPL", u):
            return "strong-copyleft"
        if any(k in u for k in ("LGPL", "MPL", "EPL", "CDDL", "LESSER")):
            return "weak-copyleft"
        if any(k in u for k in ("PROPRIETARY", "NVIDIA", "EULA", "COMMERCIAL")):
            return "proprietary"
        if any(k in u for k in ("MIT", "BSD", "APACHE", "ISC", "PSF", "PYTHON", "ZLIB", "HPND", "UNLICENSE",
                                "PUBLIC-DOMAIN", "PUBLIC DOMAIN", "CC0", "BSL", "0BSD", "CMU", "WTFPL", "X11")):
            return "permissive"
        return "unknown"
    rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    ors = [s for s in re.split(r"\s+OR\s+|\s*/\s*", lic) if s.strip()]
    cats = []
    for alt in ors:
        ands = [one(s) for s in re.split(r"\s+AND\s+|\s+WITH\s+", alt.strip("() ")) if s.strip()]
        cats.append(max(ands, key=lambda c: rank[c]) if ands else "unknown")
    if not cats:
        return "unknown"
    known = [c for c in cats if c != "unknown"]
    return min(known, key=lambda c: rank[c]) if known else "unknown"


def judge(name, cat, allow):
    if cat == "strong-copyleft":
        return ("OK", "허용 목록(저장소를 AGPL-3.0으로 배포)") if name in allow else ("FAIL", "강한 카피레프트, 허용 목록에 없음")
    if cat == "weak-copyleft":
        return "OK", "수정 없이 별도 라이브러리로 사용"
    if cat in ("proprietary", "unknown"):
        return "REVIEW", "이용 조건 확인 필요"
    return "OK", ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entry", action="append", required=True, help="실행 진입 파일(여러 번 지정 가능)")
    ap.add_argument("--allow", action="append", default=None, help="허용하는 강한 카피레프트 패키지(기본: ultralytics 계열)")
    ap.add_argument("--md", help="마크다운 보고서 경로")
    ap.add_argument("--csv", help="CSV 목록 경로")
    args = ap.parse_args()
    allow = {norm_name(a) for a in (args.allow or DEFAULT_ALLOW)}

    external, files = collect_imports(args.entry)
    dists = installed()
    pkg_map = md.packages_distributions()
    top, unresolved = set(), []
    for mod in sorted(external):
        owners = [norm_name(n) for n in pkg_map.get(mod, [])]
        owners = [o for o in owners if o in dists]
        if not owners:      # conda로 설치해 모듈 목록(RECORD·top_level.txt)이 없는 배포판은 이름으로 찾는다
            owners = [o for o in dict.fromkeys((norm_name(MODULE_ALIAS.get(mod, mod)), norm_name(mod))) if o in dists]
        if owners:
            top.update(owners)
        else:
            unresolved.append(mod)
    via = closure(sorted(top), dists)

    rows = []
    for n in sorted(via):
        d = dists[n]
        lic, src = license_of(d)
        cat = category_of(lic)
        verdict, note = judge(n, cat, allow)
        rows.append({"package": d.metadata["Name"], "version": d.version, "license": lic, "source": src,
                     "category": cat, "verdict": verdict, "note": note,
                     "used_as": "직접" if via[n] == "직접" else "의존(%s)" % dists[via[n]].metadata["Name"]})

    counts = collections.Counter(r["category"] for r in rows)
    verdicts = collections.Counter(r["verdict"] for r in rows)
    env = "%s (Python %s)" % (sys.prefix, sys.version.split()[0])
    print("실행 환경      %s" % env)
    print("진입 파일      %s" % ", ".join(args.entry))
    print("코드 파일      %d개 (저장소 안 모듈 포함)" % len(files))
    print("외부 패키지    직접 %d종, 의존 포함 %d종" % (len(top), len(rows)))
    for c in CATEGORY_ORDER:
        print("  %-16s %3d  %s" % (c, counts[c], CATEGORY_KO[c]))
    print("판정           OK %d, REVIEW %d, FAIL %d" % (verdicts["OK"], verdicts["REVIEW"], verdicts["FAIL"]))
    for r in rows:
        if r["category"] != "permissive":
            print("  %-8s %-24s %-10s %-29s %s %s" % ("[%s]" % r["verdict"], r["package"], r["version"], r["license"][:29],
                                                   r["used_as"], r["note"]))
    if unresolved:
        print("배포판을 못 찾은 모듈(설치 안 됨 또는 선택 기능): %s" % ", ".join(unresolved))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["package"])
            w.writeheader()
            w.writerows(rows)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("# 의존 패키지 라이선스 점검\n\n- 실행 환경: `%s`\n- 진입 파일: %s\n- 외부 패키지: 직접 %d종, 의존 포함 %d종\n\n"
                    % (env, ", ".join("`%s`" % e for e in args.entry), len(top), len(rows)))
            f.write("| 분류 | 개수 |\n|---|---:|\n")
            for c in CATEGORY_ORDER:
                f.write("| %s | %d |\n" % (CATEGORY_KO[c], counts[c]))
            f.write("\n| 판정 | 패키지 | 버전 | 라이선스 | 분류 | 사용 | 비고 |\n|---|---|---|---|---|---|---|\n")
            for r in sorted(rows, key=lambda r: (CATEGORY_ORDER.index(r["category"]), r["package"].lower())):
                f.write("| %s | %s | %s | %s | %s | %s | %s |\n" % (r["verdict"], r["package"], r["version"], r["license"],
                                                                 CATEGORY_KO[r["category"]], r["used_as"], r["note"]))
    return 1 if verdicts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
