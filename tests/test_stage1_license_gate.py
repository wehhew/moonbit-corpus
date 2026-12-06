"""Stage 1 unit and integration tests for compound SPDX evaluation, physical LICENSE/NOTICE audit, and transitive contamination."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.quality.license_gate import (
    ModuleLicenseAudit,
    audit_module_directory,
    evaluate_spdx_expression,
    load_license_policy,
    normalize_spdx_expression,
    propagate_dependency_licenses,
    render_third_party_notices,
    write_license_audit_report,
)

MIT_LICENSE_TEXT = """\
MIT License

Copyright (c) 2025 Alice Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
"""

APACHE2_TEMPLATE_TAIL = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.
      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

   APPENDIX: How to apply the Apache License to your work.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
"""

BSD2_LICENSE_TEXT = """\
BSD 2-Clause License

Copyright (c) 2024, Bob Systems

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice.
"""


def _make_module(
    root: Path,
    rel_dir: str,
    *,
    name: str,
    version: str = "0.1.0",
    spdx: str = "MIT",
    deps: list[str] | None = None,
    license_files: dict[str, str] | None = None,
    notice_files: dict[str, str] | None = None,
    mbt_files: dict[str, str] | None = None,
    repository: str = "",
) -> Path:
    mod_dir = root / rel_dir
    mod_dir.mkdir(parents=True, exist_ok=True)
    dep_lines = ""
    if deps:
        quoted = ",\n  ".join(f'"{d}"' for d in deps)
        dep_lines = f"\nimport {{\n  {quoted},\n}}\n"
    repo_line = f'\nrepository = "{repository}"\n' if repository else ""
    mod_content = f'name = "{name}"\nversion = "{version}"\nlicense = "{spdx}"{repo_line}{dep_lines}'
    write_text_lf_nobom(mod_dir / "moon.mod", mod_content)

    for fname, txt in (license_files or {}).items():
        write_text_lf_nobom(mod_dir / fname, txt)
    for fname, txt in (notice_files or {}).items():
        write_text_lf_nobom(mod_dir / fname, txt)
    for fname, txt in (mbt_files or {"lib.mbt": "pub fn answer() -> Int { 42 }\n"}).items():
        write_text_lf_nobom(mod_dir / fname, txt)
    return mod_dir


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("MIT", "permissive"),
        ("Apache-2.0", "permissive"),
        ("BSD-2-Clause", "permissive"),
        ("BSD-3-Clause", "permissive"),
        ("ISC", "permissive"),
        ("0BSD", "permissive"),
        ("Unlicense", "permissive"),
        ("CC0-1.0", "permissive"),
        ("MIT-0", "permissive"),
        ("Zlib", "permissive"),
        ("BSL-1.0", "permissive"),
        ("Apache-2.0 WITH LLVM-exception", "permissive"),
        ("apache-2.0 with llvm-exception", "permissive"),
        ("MIT AND Apache-2.0", "permissive"),
        ("mit and bsd-3-clause", "permissive"),
        ("(MIT OR GPL-3.0-only)", "permissive"),
        ("GPL-3.0-only OR Apache-2.0", "permissive"),
        ("((GPL-3.0-only OR MIT) AND (Apache-2.0 WITH LLVM-exception))", "permissive"),
        ("MIT OR LicenseRef-Proprietary", "permissive"),
        ("CC-BY-SA-4.0", "share_alike"),
        ("MIT AND CC-BY-SA-4.0", "share_alike"),
        ("CC-BY-SA-4.0 OR GPL-3.0-only", "share_alike"),
        ("MIT OR CC-BY-SA-4.0", "permissive"),
        ("Apache-2.0 AND MPL-2.0", "rejected"),
        ("MIT AND LicenseRef-Proprietary", "rejected"),
        ("CC-BY-SA-4.0 AND GPL-3.0-only", "rejected"),
        ("(MPL-2.0 OR LGPL-2.1-only)", "rejected"),
        ("GPL-3.0-only", "rejected"),
        ("AGPL-3.0-or-later", "rejected"),
        ("LGPL-2.1", "rejected"),
        ("MPL-2.0", "rejected"),
        ("CC-BY-NC-4.0", "rejected"),
        ("CC-BY-NC-ND-4.0", "rejected"),
        ("NOASSERTION", "rejected"),
        ("NONE", "rejected"),
        ("", "rejected"),
        ("   ", "rejected"),
        (None, "rejected"),
        ("MIT / Apache-2.0", "rejected"),
        ("((MIT", "rejected"),
        ("MIT AND", "rejected"),
        ("MIT OR not a valid spdx key", "rejected"),
        ("Apache 2.0", "rejected"),
    ],
)
def test_evaluate_spdx_expression_matrix(expr: str | None, expected: str) -> None:
    policy = load_license_policy()
    assert evaluate_spdx_expression(expr, policy) == expected


def test_normalize_spdx_expression() -> None:
    assert normalize_spdx_expression("mit and apache-2.0") == "MIT AND Apache-2.0"
    assert normalize_spdx_expression("(mit or gpl-3.0-only)") == "MIT OR GPL-3.0-only"
    assert normalize_spdx_expression("MIT / Apache-2.0") == ""
    assert normalize_spdx_expression("") == ""


def test_missing_physical_license_quarantined_and_code_filename_not_confused(tmp_path: Path) -> None:
    # Even if a module has `license.mbt`, lack of a prose LICENSE/COPYING file must quarantine it
    mod_dir = _make_module(
        tmp_path,
        "no_license_pkg",
        name="alice/nolicense",
        spdx="MIT",
        license_files={},
        mbt_files={"license.mbt": "pub fn check_license() -> Bool { true }\n"},
    )
    audit = audit_module_directory(mod_dir)
    assert audit.status == "quarantined_missing_license"
    assert not audit.is_permissive
    assert "missing_physical_license_file" in audit.reasons

    # Empty whitespace-only LICENSE must also be quarantined
    empty_lic_dir = _make_module(
        tmp_path,
        "empty_license_pkg",
        name="alice/emptylic",
        spdx="MIT",
        license_files={"LICENSE": "   \n\t\n"},
    )
    empty_audit = audit_module_directory(empty_lic_dir)
    assert empty_audit.status == "quarantined_missing_license"

    # Trusted official override admits verified official sub-packages without local LICENSE
    official_audit = audit_module_directory(mod_dir, declared_spdx="Apache-2.0", trusted_official_override=True)
    assert official_audit.status == "permissive"
    assert official_audit.is_permissive


def test_moon_new_unfilled_template_quarantine_vs_valid_accompanying_notice(tmp_path: Path) -> None:
    # Raw `moon new` module: Apache-2.0 LICENSE still has unfilled `Copyright [yyyy] [name of copyright owner]`
    # and no real copyright line anywhere -> must be quarantined
    raw_new_dir = _make_module(
        tmp_path,
        "moon_new_raw",
        name="username/demo",
        spdx="Apache-2.0",
        license_files={"LICENSE": APACHE2_TEMPLATE_TAIL},
    )
    raw_audit = audit_module_directory(raw_new_dir)
    assert raw_audit.status == "quarantined_unfilled_template"
    assert not raw_audit.is_permissive
    assert any("Copyright [yyyy] [name of copyright owner]" in r for r in raw_audit.reasons)

    # Same Apache-2.0 LICENSE (with appendix boilerplate intact), accompanied by a real NOTICE file -> accepted!
    noticed_dir = _make_module(
        tmp_path,
        "apache_with_notice",
        name="org/real_pkg",
        spdx="Apache-2.0",
        license_files={"LICENSE": APACHE2_TEMPLATE_TAIL},
        notice_files={"NOTICE": "real_pkg\nCopyright 2025 MoonBit Ecosystem Authors\n"},
    )
    noticed_audit = audit_module_directory(noticed_dir)
    assert noticed_audit.status == "permissive"
    assert noticed_audit.copyright_lines == ["Copyright 2025 MoonBit Ecosystem Authors"]
    assert "MoonBit Ecosystem Authors" in noticed_audit.notice_text

    # Dual-licensed module with unfilled Apache appendix in LICENSE-APACHE + filled LICENSE-MIT -> accepted!
    dual_dir = _make_module(
        tmp_path,
        "dual_mit_apache",
        name="org/dual_pkg",
        spdx="MIT OR Apache-2.0",
        license_files={
            "LICENSE-APACHE": APACHE2_TEMPLATE_TAIL,
            "LICENSE-MIT": MIT_LICENSE_TEXT,
        },
    )
    dual_audit = audit_module_directory(dual_dir)
    assert dual_audit.status == "permissive"
    assert "Copyright (c) 2025 Alice Contributors" in dual_audit.copyright_lines


@pytest.mark.parametrize(
    ("bad_license_text", "expected_substr"),
    [
        ("GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n", "GNU GENERAL PUBLIC LICENSE"),
        ("GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3\n", "GNU AFFERO GENERAL PUBLIC LICENSE"),
        ("GNU LESSER GENERAL PUBLIC LICENSE\nVersion 2.1\n", "GNU LESSER GENERAL PUBLIC LICENSE"),
        ("Mozilla Public License Version 2.0\n", "Mozilla Public License"),
        ("Copyright 2025 Corp. All rights reserved.\n", "All rights reserved"),
        ("Licensed under the MoonBit Public Source License v1.\n", "MoonBit Public Source License"),
        ("Creative Commons Attribution-NonCommercial 4.0\n", "Attribution-NonCommercial"),
    ],
)
def test_contradiction_between_permissive_moon_mod_and_license_text(
    tmp_path: Path,
    bad_license_text: str,
    expected_substr: str,
) -> None:
    slug = expected_substr.lower().replace(" ", "_")[:20]
    mod_dir = _make_module(
        tmp_path,
        f"contradict_lic_{slug}",
        name=f"evil/{slug}",
        spdx="MIT",
        license_files={"LICENSE": bad_license_text},
    )
    audit = audit_module_directory(mod_dir)
    assert audit.status == "rejected_contradiction"
    assert not audit.is_permissive
    assert any(expected_substr in r for r in audit.reasons)


def test_contradiction_in_mbt_top_comment_headers_vs_safe_code_literals(tmp_path: Path) -> None:
    # Line comment in top 30 lines claiming All rights reserved despite moon.mod = MIT + MIT LICENSE
    line_hdr_dir = _make_module(
        tmp_path,
        "hdr_all_rights",
        name="evil/header_arr",
        spdx="MIT",
        license_files={"LICENSE": MIT_LICENSE_TEXT},
        mbt_files={
            "src/secret.mbt": (
                "// Copyright 2025 Proprietary Inc. All rights reserved.\n"
                "pub fn compute() -> Int { 1 }\n"
            )
        },
    )
    hdr_audit = audit_module_directory(line_hdr_dir)
    assert hdr_audit.status == "rejected_contradiction"
    assert any("All rights reserved" in r for r in hdr_audit.reasons)

    # Block comment in top 30 lines claiming GPL despite moon.mod = Apache-2.0
    block_hdr_dir = _make_module(
        tmp_path,
        "hdr_block_gpl",
        name="evil/header_gpl",
        spdx="Apache-2.0",
        license_files={"LICENSE": MIT_LICENSE_TEXT},
        mbt_files={
            "lib.mbt": (
                "/*\n"
                " * Licensed under the GNU GENERAL PUBLIC LICENSE v3.\n"
                " */\n"
                "pub fn f() -> Int { 2 }\n"
            )
        },
    )
    block_audit = audit_module_directory(block_hdr_dir)
    assert block_audit.status == "rejected_contradiction"
    assert any("GNU GENERAL PUBLIC LICENSE" in r for r in block_audit.reasons)

    # String literal in code (not a comment) and comment past line 30 must NOT false-positive,
    # and `.mooncakes` vendored files must be ignored
    safe_lines = ["///|", "pub fn banner() -> String {", '  "All rights reserved"'] + [
        f"  // filler line {i}" for i in range(35)
    ] + ["  // All rights reserved beyond line 30", "}"]
    safe_dir = _make_module(
        tmp_path,
        "safe_literal_pkg",
        name="good/safe_pkg",
        spdx="MIT",
        license_files={"LICENSE": MIT_LICENSE_TEXT},
        mbt_files={"lib.mbt": "\n".join(safe_lines) + "\n"},
    )
    (safe_dir / ".mooncakes" / "gpl_dep").mkdir(parents=True)
    write_text_lf_nobom(
        safe_dir / ".mooncakes" / "gpl_dep" / "LICENSE",
        "GNU GENERAL PUBLIC LICENSE\n",
    )
    safe_audit = audit_module_directory(safe_dir)
    assert safe_audit.status == "permissive"


def test_legacy_moon_mod_json_and_british_licence_with_bom(tmp_path: Path) -> None:
    mod_dir = tmp_path / "legacy_json_mod"
    mod_dir.mkdir()
    mod_json = {
        "name": "legacy/pkg",
        "version": "0.2.1",
        "license": "BSD-2-Clause",
        "repository": "https://github.com/example/legacy-pkg",
        "deps": {"moonbitlang/x": "0.4.0"},
    }
    (mod_dir / "moon.mod.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps(mod_json).encode("utf-8")
    )
    (mod_dir / "LICENCE.txt").write_bytes(b"\xef\xbb\xbf" + BSD2_LICENSE_TEXT.encode("utf-8"))
    write_text_lf_nobom(mod_dir / "main.mbt", "pub fn ok() -> Int { 7 }\n")

    audit = audit_module_directory(mod_dir)
    assert audit.status == "permissive"
    assert audit.module_name == "legacy/pkg"
    assert audit.version == "0.2.1"
    assert audit.deps == ["moonbitlang/x"]
    assert "Copyright (c) 2024, Bob Systems" in audit.copyright_lines


def test_transitive_and_cyclic_dependency_contamination(tmp_path: Path) -> None:
    # Graph 1: Linear + cyclic contamination through MPL-2.0 and LGPL-2.1
    #   app (MIT) -> mid_a (Apache-2.0) -> mid_b (MIT) -> mpl_core (MPL-2.0)
    #   and cycle mid_a <-> mid_b
    # Graph 2: Cyclic 3-ring c1 -> c2 -> c3 -> c1 where c3 -> lgpl_leaf (LGPL-2.1-only)
    # Graph 3: Benign cycle clean_x <-> clean_y (both MIT) + dual_dep (MIT OR GPL-3.0-only) -> remains permissive!
    app_dir = _make_module(
        tmp_path,
        "app",
        name="acme/app",
        spdx="MIT",
        deps=["acme/mid_a@0.1.0", "moonbitlang/core@0.1.0"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    mid_a_dir = _make_module(
        tmp_path,
        "mid_a",
        name="acme/mid_a",
        spdx="Apache-2.0",
        deps=["acme/mid_b"],
        license_files={"LICENSE": BSD2_LICENSE_TEXT},
    )
    mid_b_dir = _make_module(
        tmp_path,
        "mid_b",
        name="acme/mid_b",
        spdx="MIT",
        deps=["acme/mid_a", "acme/mpl_core"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    mpl_dir = _make_module(
        tmp_path,
        "mpl_core",
        name="acme/mpl_core",
        spdx="MPL-2.0",
        license_files={"LICENSE": "Mozilla Public License Version 2.0\nCopyright 2025 Moz\n"},
    )

    c1_dir = _make_module(
        tmp_path,
        "c1",
        name="ring/c1",
        spdx="MIT",
        deps=["ring/c2"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    c2_dir = _make_module(
        tmp_path,
        "c2",
        name="ring/c2",
        spdx="MIT",
        deps=["ring/c3"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    c3_dir = _make_module(
        tmp_path,
        "c3",
        name="ring/c3",
        spdx="MIT",
        deps=["ring/c1", "ring/lgpl_leaf"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    lgpl_dir = _make_module(
        tmp_path,
        "lgpl_leaf",
        name="ring/lgpl_leaf",
        spdx="LGPL-2.1-only",
        license_files={"COPYING.LESSER": "GNU LESSER GENERAL PUBLIC LICENSE Version 2.1\n"},
    )

    clean_x_dir = _make_module(
        tmp_path,
        "clean_x",
        name="safe/clean_x",
        spdx="MIT",
        deps=["safe/clean_y", "safe/clean_x", "safe/dual_dep"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    clean_y_dir = _make_module(
        tmp_path,
        "clean_y",
        name="safe/clean_y",
        spdx="MIT",
        deps=["safe/clean_x"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    dual_dep_dir = _make_module(
        tmp_path,
        "dual_dep",
        name="safe/dual_dep",
        spdx="MIT OR GPL-3.0-only",
        license_files={"LICENSE-MIT": MIT_LICENSE_TEXT},
    )

    raw_audits: dict[str, ModuleLicenseAudit] = {
        a.module_name: a
        for a in (
            audit_module_directory(d)
            for d in (
                app_dir,
                mid_a_dir,
                mid_b_dir,
                mpl_dir,
                c1_dir,
                c2_dir,
                c3_dir,
                lgpl_dir,
                clean_x_dir,
                clean_y_dir,
                dual_dep_dir,
            )
        )
    }

    assert raw_audits["acme/app"].status == "permissive"
    assert raw_audits["acme/mpl_core"].status == "rejected_spdx"
    assert raw_audits["ring/lgpl_leaf"].status == "rejected_spdx"

    propagated = propagate_dependency_licenses(raw_audits)

    assert propagated["acme/app"].status == "quarantined_copyleft_dep"
    assert propagated["acme/app"].contamination_chain == [
        "acme/app",
        "acme/mid_a",
        "acme/mid_b",
        "acme/mpl_core",
    ]
    assert propagated["acme/mid_a"].status == "quarantined_copyleft_dep"
    assert propagated["acme/mid_a"].contamination_chain == [
        "acme/mid_a",
        "acme/mid_b",
        "acme/mpl_core",
    ]
    assert propagated["acme/mid_b"].status == "quarantined_copyleft_dep"
    assert propagated["acme/mid_b"].contamination_chain == ["acme/mid_b", "acme/mpl_core"]
    assert propagated["acme/mpl_core"].status == "rejected_spdx"

    assert propagated["ring/c1"].status == "quarantined_copyleft_dep"
    assert propagated["ring/c1"].contamination_chain == [
        "ring/c1",
        "ring/c2",
        "ring/c3",
        "ring/lgpl_leaf",
    ]
    assert propagated["ring/c2"].status == "quarantined_copyleft_dep"
    assert propagated["ring/c2"].contamination_chain == ["ring/c2", "ring/c3", "ring/lgpl_leaf"]
    assert propagated["ring/c3"].status == "quarantined_copyleft_dep"
    assert propagated["ring/c3"].contamination_chain == ["ring/c3", "ring/lgpl_leaf"]

    assert propagated["safe/clean_x"].status == "permissive"
    assert propagated["safe/clean_x"].contamination_chain == []
    assert propagated["safe/clean_y"].status == "permissive"
    assert propagated["safe/dual_dep"].status == "permissive"

    # Explicit deps_graph override: wire safe/clean_x -> evil_contradiction -> propagates contamination!
    evil_contradict_dir = _make_module(
        tmp_path,
        "evil_contra",
        name="evil/contra",
        spdx="MIT",
        license_files={"LICENSE": "GNU GENERAL PUBLIC LICENSE Version 3\n"},
    )
    override_audits = {
        "safe/clean_x": raw_audits["safe/clean_x"],
        "evil/contra": audit_module_directory(evil_contradict_dir),
    }
    override_res = propagate_dependency_licenses(
        override_audits,
        {"safe/clean_x": ["evil/contra"], "evil/contra": []},
    )
    assert override_res["safe/clean_x"].status == "quarantined_copyleft_dep"
    assert override_res["safe/clean_x"].contamination_chain == ["safe/clean_x", "evil/contra"]


def test_dual_mit_or_gpl_physical_license_files(tmp_path: Path) -> None:
    # Genuine dual-licensed repo shipping BOTH LICENSE-MIT and LICENSE-GPL -> elects MIT ("permissive")
    both_dir = _make_module(
        tmp_path,
        "dual_both",
        name="dual/both",
        spdx="(MIT OR GPL-3.0-only)",
        license_files={
            "LICENSE-MIT": MIT_LICENSE_TEXT,
            "LICENSE-GPL": "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
        },
    )
    both_audit = audit_module_directory(both_dir)
    assert both_audit.status == "permissive"
    assert both_audit.license_files == ["LICENSE-MIT"]
    assert "GNU GENERAL PUBLIC LICENSE" not in both_audit.license_text

    # Fake dual-licensed repo claiming `MIT OR GPL-3.0-only` but ONLY shipping GPL LICENSE -> rejected_contradiction
    gpl_only_dir = _make_module(
        tmp_path,
        "dual_gpl_only",
        name="dual/gpl_only",
        spdx="(MIT OR GPL-3.0-only)",
        license_files={
            "LICENSE": "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
        },
    )
    gpl_only_audit = audit_module_directory(gpl_only_dir)
    assert gpl_only_audit.status == "rejected_contradiction"



def test_third_party_notices_and_audit_report_generation(tmp_path: Path) -> None:
    zeta_mit = _make_module(
        tmp_path,
        "zeta",
        name="zeta/mit_lib",
        version="1.2.0",
        spdx="MIT",
        repository="https://github.com/zeta/mit_lib",
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    alpha_apache = _make_module(
        tmp_path,
        "alpha",
        name="alpha/apache_lib",
        version="0.3.0",
        spdx="Apache-2.0",
        license_files={"LICENSE": APACHE2_TEMPLATE_TAIL},
        notice_files={"NOTICE": "Apache Lib Notice\nCopyright 2026 Alpha Foundation\n"},
    )
    beta_bsd = _make_module(
        tmp_path,
        "beta",
        name="beta/bsd_lib",
        version="0.1.0",
        spdx="BSD-2-Clause",
        license_files={"LICENSE": BSD2_LICENSE_TEXT},
    )
    rejected_gpl = _make_module(
        tmp_path,
        "gpl",
        name="omega/gpl_secret",
        spdx="MIT",
        license_files={"LICENSE": "GNU GENERAL PUBLIC LICENSE Version 3\n"},
    )
    missing_lic = _make_module(
        tmp_path,
        "missing",
        name="delta/missing_lic",
        spdx="MIT",
        license_files={},
    )

    # Audit in intentionally scrambled order to prove deterministic sorting
    audits = [
        audit_module_directory(zeta_mit),
        audit_module_directory(rejected_gpl),
        audit_module_directory(beta_bsd),
        audit_module_directory(missing_lic),
        audit_module_directory(alpha_apache),
    ]

    notices_md = render_third_party_notices(audits)
    notices_md_reversed = render_third_party_notices(list(reversed(audits)))
    assert notices_md == notices_md_reversed

    # Accepted modules appear in strict alphabetical order by module name
    idx_alpha = notices_md.index("## alpha/apache_lib (0.3.0)")
    idx_beta = notices_md.index("## beta/bsd_lib (0.1.0)")
    idx_zeta = notices_md.index("## zeta/mit_lib (1.2.0)")
    assert idx_alpha < idx_beta < idx_zeta

    # Apache NOTICE text and MIT/BSD copyright attributions are preserved
    assert "Apache Lib Notice" in notices_md
    assert "Copyright 2026 Alpha Foundation" in notices_md
    assert "Copyright (c) 2024, Bob Systems" in notices_md
    assert "Copyright (c) 2025 Alice Contributors" in notices_md

    # Rejected and quarantined modules never appear in THIRD_PARTY_NOTICES.md
    assert "omega/gpl_secret" not in notices_md
    assert "delta/missing_lic" not in notices_md

    report_path = tmp_path / "reports" / "license_audit.json"
    report = write_license_audit_report(report_path, audits)

    raw_bytes = report_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes

    loaded = json.loads(raw_bytes.decode("utf-8"))
    assert loaded == report
    assert report["total_modules"] == 5
    assert report["accepted_permissive_count"] == 3
    assert report["accepted_share_alike_count"] == 0
    assert report["quarantined_count"] == 1
    assert report["rejected_count"] == 1
    assert report["status_counts"] == {
        "permissive": 3,
        "quarantined_missing_license": 1,
        "rejected_contradiction": 1,
    }
    assert [m["module_name"] for m in report["modules"]] == [
        "alpha/apache_lib",
        "beta/bsd_lib",
        "delta/missing_lic",
        "omega/gpl_secret",
        "zeta/mit_lib",
    ]


def test_bsd_all_rights_reserved_attribution_and_apache_clause_4c_not_misclassified(
    tmp_path: Path,
) -> None:
    """Real-world regression test from pilot run:
    1. BSD-3-Clause / Go / V8 / fdlibm 'Copyright ... All rights reserved.' accompanied by
       permissive grant text in NOTICE or `.mbt` headers must NOT trigger `rejected_contradiction`
       (nor cascade `quarantined_copyleft_dep` onto downstream dependents).
    2. Apache-2.0 Section 4(c) '(c) You must retain, in the Source form of any Derivative Works'
       must NOT be extracted as a copyright holder line or bypass unfilled-template detection.
    3. `MulanPSL-2.0` is recognized as permissive.
    """
    full_apache_with_4c_unfilled = (
        APACHE2_TEMPLATE_TAIL
        + "\n   4. Redistribution.\n"
        + "      (c) You must retain, in the Source form of any Derivative Works\n"
        + "          that You distribute, all copyright, patent, trademark, and\n"
        + "          attribution notices from the Source form of the Work.\n"
    )
    unfilled_4c_dir = _make_module(
        tmp_path,
        "unfilled_apache_4c",
        name="demo/unfilled_4c",
        spdx="Apache-2.0",
        license_files={"LICENSE": full_apache_with_4c_unfilled},
    )
    unfilled_4c_audit = audit_module_directory(unfilled_4c_dir)
    assert unfilled_4c_audit.status == "quarantined_unfilled_template"
    assert unfilled_4c_audit.copyright_lines == []

    # Official-style `moonbitlang/x` & `moonbitlang/core` BSD attributions in NOTICE + `.mbt` headers
    x_dir = _make_module(
        tmp_path,
        "moonbitlang_x",
        name="moonbitlang/x",
        spdx="Apache-2.0",
        license_files={
            "LICENSE": "Apache License, Version 2.0\nCopyright 2025 International Digital Economy Academy\n"
        },
        notice_files={
            "NOTICE": (
                "Copyright 2016, the V8 project authors. All rights reserved.\n"
                "Redistribution and use in source and binary forms, with or without\n"
                "modification, are permitted provided that the following conditions are met:\n"
            )
        },
        mbt_files={
            "bcrypt/bcrypt_go_test.mbt": (
                "// Copyright 2025 International Digital Economy Academy\n"
                "// Licensed under the Apache License, Version 2.0\n"
                "// Copyright 2011 The Go Authors. All rights reserved.\n"
                "// Use of this source code is governed by a BSD-style license.\n"
                "pub fn check_hash() -> Int { 1 }\n"
            ),
            "math/algebraic.mbt": (
                "// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.\n"
                "// Permission to use, copy, modify, and distribute this software is freely granted.\n"
                "pub fn cbrt_approx(x : Double) -> Double { x }\n"
            ),
        },
    )
    downstream_dir = _make_module(
        tmp_path,
        "downstream_app",
        name="community/app",
        spdx="Apache-2.0",
        deps=["moonbitlang/x"],
        license_files={"LICENSE": MIT_LICENSE_TEXT},
    )
    mulan_dir = _make_module(
        tmp_path,
        "mulan_pkg",
        name="rabbyte/suffix-array",
        spdx="MulanPSL-2.0",
        license_files={
            "LICENSE": "Mulan Permissive Software License, Version 2\nCopyright (c) 2025 rabbyte\n"
        },
    )

    raw_map = {
        "moonbitlang/x": audit_module_directory(x_dir),
        "community/app": audit_module_directory(downstream_dir),
        "rabbyte/suffix-array": audit_module_directory(mulan_dir),
    }
    propagated = propagate_dependency_licenses(raw_map)
    assert propagated["moonbitlang/x"].status == "permissive"
    assert propagated["community/app"].status == "permissive"
    assert propagated["rabbyte/suffix-array"].status == "permissive"

    # Full verbatim Apache-2.0 LICENSE (with `END OF TERMS AND CONDITIONS` before `APPENDIX`)
    # on a real author namespace is accepted, whereas `username/*` moon-new scaffold is quarantined.
    verbatim_apache2 = (
        "Apache License\nVersion 2.0, January 2004\n"
        "1. Definitions.\n   ...\n"
        "   END OF TERMS AND CONDITIONS\n\n"
        "   APPENDIX: How to apply the Apache License to your work.\n"
        "   Copyright [yyyy] [name of copyright owner]\n"
    )
    real_apache_mod = _make_module(
        tmp_path,
        "real_apache_verbatim",
        name="CAIMEOX/functor",
        spdx="Apache-2.0",
        repository="https://github.com/CAIMEOX/functor",
        license_files={"LICENSE": verbatim_apache2},
    )
    assert audit_module_directory(real_apache_mod).status == "permissive"

    scaffold_apache_mod = _make_module(
        tmp_path,
        "scaffold_apache_verbatim",
        name="username/hello",
        spdx="Apache-2.0",
        license_files={"LICENSE": verbatim_apache2},
    )
    assert audit_module_directory(scaffold_apache_mod).status == "quarantined_unfilled_template"

