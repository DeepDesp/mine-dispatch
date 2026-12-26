import io
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import app

REAL_ROSTER = Path(
    os.getenv("MINE_ROSTER_CSV")
    or (Path(__file__).resolve().parent.parent / "mine" / "值班表.csv")
)


class TestMineDispatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app.app.config["DB"] = os.path.join(tmp.name, "test.sqlite")
        self.client = app.app.test_client()
        self.sample_csv = (
            ",".join(app.FIELDS)
            + "\n2026/12/20,EMP001,张伟,安全管理,一采区安全组,安全监察部,是"
            + "\n2026/12/20,EMP004,李强,机电维修,综采机电一队,机电运输部,是"
            + "\n2026/12/20,EMP007,陈杰,支护维护,支架维修一班,生产技术部,是"
            + "\n2026/12/20,EMP009,杨磊,一线人员,一班班组长,生产部,否"
            + "\n2026/12/20,EMP010,周敏,一线人员,二班班组长,生产部,否"
            + "\n2026/12/20,EMP011,赵刚,应急值班,全矿区应急组,调度指挥中心,是"
            + "\n2026/12/20,EMP012,孙涛,应急值班,矿井救援备勤组,调度指挥中心,是"
        )

    def _make_img(self, size=(120, 80), color=(120, 120, 120), solid=False):
        w, h = size
        if solid:
            arr = np.full((h, w, 3), color, dtype=np.uint8)
        else:
            # Deterministic non-flat test texture so the blank-frame gate does not trigger.
            xs = np.linspace(-25, 25, w, dtype=np.float32)[None, :]
            ys = np.linspace(-15, 15, h, dtype=np.float32)[:, None]
            base = np.array(color, dtype=np.float32)[None, None, :]
            arr = np.clip(base + xs[:, :, None] + ys[:, :, None], 0, 255).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(b, "PNG")
        b.seek(0)
        return b

    def _scan(self, mode="demo", codes=("R01", "R08"), filename="R01_R08.png",
              csv_bytes=None, day="2026-12-20", color=(120, 120, 120),
              enhance="1", use_cache="1", yolo_mode="vlm_only"):
        csv_data = csv_bytes if csv_bytes is not None else self.sample_csv.encode("gbk")
        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            return self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": mode,
                    "yolo_mode": yolo_mode,
                    "code": list(codes),
                    "day": day,
                    "enhance": enhance,
                    "use_cache": use_cache,
                    "csv": (io.BytesIO(csv_data), "test.csv"),
                    "image": (self._make_img(color=color), filename),
                },
            )

    def test_01_demo_and_official_config(self):
        cfg = self.client.get("/config").json
        self.assertEqual(len(cfg["risks"]), 8)
        self.assertEqual(cfg["risks"]["R01"]["name"], "有大块煤（中风险）")
        self.assertIn("一线人员", cfg["risks"]["R01"]["roles"])
        self.assertIn("班组长", cfg["risks"]["R08"]["roles"])

        res = self._scan(mode="demo", codes=("R01", "R03", "R08"), filename="R01_R03_R08.png")
        self.assertEqual(res.status_code, 200)
        orders = res.json["agent2"]
        self.assertEqual([a["risk"]["code"] for a in orders], ["R01", "R03", "R08"])
        self.assertEqual(orders[0]["person"]["id"], "EMP004")  # 机电维修 on-duty
        self.assertEqual(orders[0]["notify_departments"], ["生产部"])  # 一线人员 off-duty
        self.assertEqual(orders[1]["person"]["id"], "EMP007")  # 支护维护 on-duty
        self.assertEqual(orders[2]["person"]["id"], "EMP001")  # 安全管理 on-duty
        self.assertEqual(orders[2]["notify_departments"], ["生产部"])  # 班组长 off-duty
        # Demo does not write to orders SQLite
        self.assertEqual(self.client.get("/orders").json, [])

    def test_02_real_roster_csv_and_preview(self):
        if not REAL_ROSTER.is_file():
            self.skipTest("Real roster CSV not present")
        raw = REAL_ROSTER.read_bytes()
        people = app.roster_for_day(raw, date(2026, 12, 20))
        self.assertEqual(len(people), 12)
        self.assertEqual(sum(1 for p in people if p["duty"]), 7)
        res = self.client.post(
            "/roster/preview",
            headers={"X-Mine": "1"},
            data={"csv": (io.BytesIO(raw), "值班表.csv")},
        )
        self.assertEqual(res.status_code, 200)
        info = res.json
        self.assertEqual(info["default_day"], "2026-12-20")
        s = info["summary"]["2026-12-20"]
        self.assertEqual(s["total"], 12)
        self.assertEqual(s["on_duty"], 7)
        self.assertIn("一线人员", s["absent_roles"])
        self.assertIn("班组长", s["absent_roles"])
        self.assertIn("生产部", s["notify_departments"])

    def test_03_absent_role_emergency_fallback(self):
        all_people = app.roster_for_day(self.sample_csv.encode("utf-8"), date(2026, 12, 20))
        order = app.route(
            {"code": "R06", "name": "矿工倚靠（按一线人员处理）", "required_roles": ["一线人员"]},
            all_people,
            demo=True,
        )
        self.assertTrue(order["is_emergency_fallback"])
        self.assertEqual(order["person"]["id"], "EMP011")
        self.assertTrue(order["duty_status"])
        self.assertEqual(order["absent_roles"], ["一线人员"])
        self.assertEqual(order["notify_departments"], ["生产部"])

    def test_04_r08_team_leader_department_match_and_escalation(self):
        all_people = app.roster_for_day(self.sample_csv.encode("utf-8"), date(2026, 12, 20))
        order = app.route({"code": "R08"}, all_people, demo=True)
        self.assertEqual(order["person"]["id"], "EMP001")
        self.assertFalse(order["is_emergency_fallback"])
        self.assertEqual(order["absent_roles"], ["班组长"])
        self.assertEqual(order["notify_departments"], ["生产部"])

        # If 安全管理 is also off-duty, must escalate to emergency with 生产部 + 安全监察部
        modified = [dict(p, duty=False) if "安全管理" in p["job"] else p for p in all_people]
        order2 = app.route({"code": "R08"}, modified, demo=True)
        self.assertTrue(order2["is_emergency_fallback"])
        self.assertEqual(order2["person"]["id"], "EMP011")
        self.assertIn("安全监察部", order2["notify_departments"])
        self.assertIn("生产部", order2["notify_departments"])

    def test_05_duplicate_employee_id_rejected(self):
        bad_csv = self.sample_csv.replace("EMP004", "EMP001").encode("utf-8")
        res = self._scan(csv_bytes=bad_csv)
        self.assertEqual(res.status_code, 400)

    def test_06_extract_json_think_fence_and_retry(self):
        router_ok = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "刮板输送机煤流画面",
            }
        )
        noisy = (
            "<think>先看看大块煤数量，有2块。</think>\n"
            "分析完成如下：\n```json\n"
            '{"visual_observations":"中段2块","risks":[{"code":"R01","evidence":"2块大煤"}],"uncertain":false,"summary":"大块煤中风险"}\n'
            "```\n仅供参考。"
        )
        parsed = app.extract_json(noisy)
        self.assertEqual(parsed["risks"][0]["code"], "R01")

        # Two-stage retry recovery: router OK (1), inspector bad then valid with <think> (2), dispatch OK (1)
        dispatch_resp = json.dumps(
            {
                "id": "EMP004",
                "matched_role": "机电维修",
                "is_emergency_fallback": False,
                "notify_departments": ["生产部"],
                "reason": "机电维修在岗",
            }
        )
        with patch.object(app, "ask", side_effect=[router_ok, "not json at all", noisy, dispatch_resp]):
            res = self._scan(mode="live", codes=("R01",), filename="coal.png")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(len(res.json["attempts"]), 3)
            self.assertEqual(res.json["agent1_stats"]["valid_calls"], 2)
            self.assertEqual(res.json["agent1_stats"]["total_calls"], 3)
            self.assertEqual(res.json["agent2"][0]["person"]["id"], "EMP004")
            self.assertEqual(res.json["agent2"][0]["notify_departments"], ["生产部"])
            self.assertEqual(len(self.client.get("/orders").json), 1)

    def test_07_mutual_exclusion_arbitration(self):
        v1 = {"risks": [{"code": "R01", "evidence": "1块"}, {"code": "R02", "evidence": "4块"}], "uncertain": False}
        out1 = app.arbitrate_vision(v1, ["R01", "R02"])
        self.assertEqual([r["code"] for r in out1["risks"]], ["R02"])
        self.assertTrue(out1["arbitration_notes"])

        v2 = {"risks": [{"code": "R03", "evidence": "一般异常"}, {"code": "R04", "evidence": "90度异常"}], "uncertain": False}
        out2 = app.arbitrate_vision(v2, ["R03", "R04", "R05"])
        self.assertEqual([r["code"] for r in out2["risks"]], ["R05"])
        self.assertTrue(out2["arbitration_notes"])

    def test_08_vision_cache_hit_and_bypass(self):
        router_ok = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "正常煤流",
            }
        )
        v_ok = json.dumps({"visual_observations": "无大块煤", "risks": [], "uncertain": False, "summary": "正常"})
        with patch.object(app, "ask", side_effect=[router_ok, v_ok, router_ok, v_ok]) as mock_ask:
            r1 = self._scan(mode="live", codes=("R01",), use_cache="1")
            self.assertFalse(r1.json["cache_hit"])
            self.assertEqual(mock_ask.call_count, 2)

            r2 = self._scan(mode="live", codes=("R01",), use_cache="1")
            self.assertTrue(r2.json["cache_hit"])
            self.assertEqual(mock_ask.call_count, 2)

            r3 = self._scan(mode="live", codes=("R01",), use_cache="0")
            self.assertFalse(r3.json["cache_hit"])
            self.assertEqual(mock_ask.call_count, 4)

    def test_09_low_light_preprocessing(self):
        # 1) Oversized dark/glare textured image -> LAB CLAHE + 28x28 align + token savings
        arr = np.full((1944, 2592, 3), 30, dtype=np.uint8)
        arr[:300, :300] = 250  # simulate localized mine-lamp glare
        arr[600:1200, 600:1400] = 85  # structural contrast
        b = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(b, "JPEG", quality=85)
        raw_bytes = b.getvalue()

        _, _, meta_on = app.preprocess_image(raw_bytes, enhance=True, max_edge=1008)
        _, _, meta_off = app.preprocess_image(raw_bytes, enhance=False, max_edge=1008)
        self.assertTrue(meta_on["enhanced"])
        self.assertFalse(meta_off["enhanced"])
        self.assertFalse(meta_on["skip_vision"])
        self.assertEqual(meta_on["proc_size"], [1008, 756])
        self.assertEqual(meta_on["proc_size"][0] % 28, 0)
        self.assertEqual(meta_on["proc_size"][1] % 28, 0)
        self.assertGreater(meta_on["token_saved_pct"], 70.0)

        # 2) Solid black/blank corrupted frame -> skip_vision=True and bypass Agent 1 API
        blank_bytes = self._make_img(size=(200, 100), color=(0, 0, 0), solid=True).getvalue()
        _, _, meta_blank = app.preprocess_image(blank_bytes, enhance=True)
        self.assertTrue(meta_blank["skip_vision"])

        with patch.object(app, "ask") as mock_ask, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            res = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "code": ["R01"],
                    "day": "2026-12-20",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (io.BytesIO(blank_bytes), "blank.png"),
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.json["vision_skipped"])
            self.assertTrue(res.json["agent1"]["uncertain"])
            self.assertEqual(res.json["agent2"], [])
            mock_ask.assert_not_called()

    def test_10_zero_risk_skips_agent2(self):
        router_ok = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "正常煤流",
            }
        )
        with patch.object(app, "ask", side_effect=[router_ok, '{"risks":[],"uncertain":false}']) as mock_ask:
            res = self._scan(mode="live", codes=("R01", "R06"))
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["agent2"], [])
            # Step 1A router + Step 1B inspector only; Agent 2 skipped
            self.assertEqual(mock_ask.call_count, 2)

    def test_11_scene_consistency_arbitration(self):
        v = {
            "has_conveyor_coal": False,
            "has_guard_plates": False,
            "miner_count": 0,
            "risks": [
                {"code": "R02", "evidence": "误报碎煤"},
                {"code": "R03", "evidence": "误报立柱"},
                {"code": "R06", "evidence": "无人误报"},
            ],
            "uncertain": False,
        }
        out = app.arbitrate_vision(v, ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"])
        self.assertEqual(out["risks"], [])
        self.assertEqual(len(out["arbitration_notes"]), 3)


    def test_12_two_stage_scene_routing_and_skip(self):
        # (a) guard_plate scene restricts scope to R03-R05 (cannot emit R02)
        gp_router = json.dumps(
            {
                "primary_scene": "guard_plate",
                "visible_elements": {"conveyor_belt": False, "guard_plates": True, "miners": 0},
                "brief": "护帮板特写",
            }
        )
        bad_domain = json.dumps({"risks": [{"code": "R02", "evidence": "跨域误报"}], "uncertain": False})
        good_gp = json.dumps({"risks": [{"code": "R04", "evidence": "90度悬垂异常"}], "uncertain": False})
        with patch.object(app, "ask", side_effect=[gp_router, bad_domain, good_gp]) as mock_ask:
            vis, logs, stats = app.run_vision_pipeline("data:image/jpeg;base64,AA==", list(app.RISKS.keys()))
            self.assertEqual([r["code"] for r in vis["risks"]], ["R04"])
            self.assertEqual(vis["scene_route"]["scoped_codes"], ["R03", "R04", "R05"])
            self.assertEqual(stats["valid_calls"], 2)
            self.assertEqual(stats["total_calls"], 3)
            self.assertEqual(mock_ask.call_count, 3)

        # (b) user checks only R06-R08 while scene is large_coal -> Step 1B skipped completely
        lc_router = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "纯煤流画面",
            }
        )
        with patch.object(app, "ask", side_effect=[lc_router]) as mock_ask:
            res = self._scan(mode="live", codes=("R06", "R07", "R08"), filename="coal_only.png", use_cache="0")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["agent1"]["risks"], [])
            self.assertEqual(res.json["agent1_stats"]["inspector_attempts"], 0)
            self.assertEqual(res.json["agent2"], [])
            mock_ask.assert_called_once()

    def test_13_static_ui_and_fallback_demo(self):
        for route_path in ("/", "/style.css", "/main.js", "/data.html"):
            with self.client.get(route_path) as r:
                self.assertEqual(r.status_code, 200, f"{route_path} returned {r.status_code}")

        res = self._scan(mode="demo", codes=tuple(app.RISKS.keys()), filename="FALLBACK.png")
        self.assertEqual(res.status_code, 200)
        orders = res.json["agent2"]
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["person"]["id"], "EMP011")
        self.assertTrue(orders[0]["is_emergency_fallback"])
        self.assertEqual(orders[0]["notify_departments"], ["生产部"])

    def test_14_staff_exhaustion_cascade_and_standby_recall(self):
        def scan_r03(busy):
            with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
                return self.client.post(
                    "/scan",
                    headers={"X-Mine": "1"},
                    data={
                        "mode": "demo",
                        "code": ["R03"],
                        "day": "2026-12-20",
                        "busy_id": list(busy),
                        "csv": (
                            io.BytesIO(
                                (
                                    self.sample_csv
                                    + "\n2026/12/20,EMP008,吴军,支护维护,支架维修二班,生产技术部,否"
                                ).encode("utf-8")
                            ),
                            "test.csv",
                        ),
                        "image": (self._make_img(), "R03.png"),
                    },
                )

        # 1) First R03 -> specialist EMP007 (陈杰)
        o1 = scan_r03([]).json["agent2"][0]
        self.assertEqual(o1["person"]["id"], "EMP007")
        self.assertFalse(o1["is_emergency_fallback"])
        self.assertFalse(o1["all_staff_busy"])

        # 2) Specialist busy -> free emergency EMP011 (赵刚) + notify 生产技术部
        o2 = scan_r03(["EMP007"]).json["agent2"][0]
        self.assertEqual(o2["person"]["id"], "EMP011")
        self.assertTrue(o2["is_emergency_fallback"])
        self.assertEqual(o2["dispatch_type"], "专责满载·应急兜底")
        self.assertEqual(o2["notify_departments"], ["生产技术部"])

        # 3) Second emergency EMP012 (孙涛)
        o3 = scan_r03(["EMP007", "EMP011"]).json["agent2"][0]
        self.assertEqual(o3["person"]["id"], "EMP012")
        self.assertTrue(o3["is_emergency_fallback"])

        # 4) Specialist + all emergency busy -> escalate + notify 调度指挥中心 + standby recall EMP008
        o4 = scan_r03(["EMP007", "EMP011", "EMP012"]).json["agent2"][0]
        self.assertIsNone(o4["person"])
        self.assertIsNone(o4["ticket"])
        self.assertTrue(o4["all_staff_busy"])
        self.assertEqual(o4["dispatch_type"], "全员已派出·升级调度")
        self.assertIn("生产技术部", o4["notify_departments"])
        self.assertIn("调度指挥中心", o4["notify_departments"])
        self.assertTrue(any(p["id"] == "EMP008" for p in o4["standby_recall"]))

    def test_15_human_arbitration_confirm_reject_override(self):
        # 1) /roster/preview returns full staff list AND persists roster_snapshots
        csv_with_off = (
            self.sample_csv
            + "\n2026/12/20,EMP008,吴军,支护维护,支架维修二班,生产技术部,否"
        ).encode("utf-8")
        prev = self.client.post(
            "/roster/preview",
            headers={"X-Mine": "1"},
            data={"csv": (io.BytesIO(csv_with_off), "roster.csv")},
        )
        self.assertEqual(prev.status_code, 200)
        staff = prev.json["staff"]["2026-12-20"]
        self.assertEqual(len(staff), 8)
        self.assertFalse(next(p for p in staff if p["id"] == "EMP008")["duty"])
        self.assertEqual(len(app.load_roster_snapshot("2026-12-20")), 8)

        # 2) Seed two live orders via mocked vision + dispatch
        router_ok = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "大块煤",
            }
        )
        vis_ok = json.dumps(
            {"visual_observations": "2块", "risks": [{"code": "R01", "evidence": "2块大煤"}], "uncertain": False, "summary": "中风险"}
        )
        disp_ok = json.dumps(
            {"id": "EMP004", "matched_role": "机电维修", "is_emergency_fallback": False, "notify_departments": ["生产部"], "reason": "在岗"}
        )
        with patch.object(app, "ask", side_effect=[router_ok, vis_ok, disp_ok]):
            s1 = self._scan(mode="live", codes=("R01",), filename="a.png", csv_bytes=csv_with_off)
        t1 = s1.json["agent2"][0]["ticket"]
        self.assertTrue(t1)

        with patch.object(app, "ask", side_effect=[router_ok, vis_ok, disp_ok]):
            s2 = self._scan(mode="live", codes=("R01",), filename="b.png", csv_bytes=csv_with_off, use_cache="0")
        t2 = s2.json["agent2"][0]["ticket"]
        self.assertTrue(t2)

        # 3) Security header & validation checks
        self.assertEqual(self.client.post("/arbitrate", json={"action": "confirm"}).status_code, 403)
        self.assertEqual(
            self.client.post("/arbitrate", headers={"X-Mine": "1"}, json={"action": "invalid"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/arbitrate", headers={"X-Mine": "1"}, json={"action": "override", "risk_code": "R99"}).status_code,
            400,
        )

        # 4) confirm updates existing order
        r_conf = self.client.post(
            "/arbitrate",
            headers={"X-Mine": "1"},
            json={"file": "a.png", "day": "2026-12-20", "demo": False, "action": "confirm", "ticket": t1, "risk_code": "R01"},
        )
        self.assertEqual(r_conf.status_code, 200)
        self.assertEqual(r_conf.json["status_label"], "人工已确认")
        self.assertTrue(r_conf.json["persisted"])

        # 5) reject marks existing order rejected=True
        r_rej = self.client.post(
            "/arbitrate",
            headers={"X-Mine": "1"},
            json={"file": "b.png", "day": "2026-12-20", "demo": False, "action": "reject", "ticket": t2, "note": "阴影误报"},
        )
        self.assertEqual(r_rej.status_code, 200)
        self.assertEqual(r_rej.json["status_label"], "已驳回误报")

        # 6) live override with risk_code="R03" and busy_ids=["EMP007"] -> Agent 2 auto-escalates to EMP011
        disp_em = json.dumps(
            {"id": "EMP011", "matched_role": "应急值班", "is_emergency_fallback": True, "notify_departments": ["生产技术部"], "reason": "专责满载应急兜底"}
        )
        with patch.object(app, "ask", side_effect=[disp_em]):
            r_ov = self.client.post(
                "/arbitrate",
                headers={"X-Mine": "1"},
                json={
                    "file": "a.png",
                    "day": "2026-12-20",
                    "demo": False,
                    "action": "override",
                    "ticket": t1,
                    "risk_code": "R03",
                    "busy_ids": ["EMP007"],
                    "note": "人工判定为护帮板异常",
                },
            )
        self.assertEqual(r_ov.status_code, 200)
        self.assertEqual(r_ov.json["status_label"], "人工判定有问题 · 已自动派单")
        ord_ov = r_ov.json["dispatch_order"]
        self.assertEqual(ord_ov["person"]["id"], "EMP011")
        self.assertEqual(ord_ov["dispatch_type"], "专责满载·应急兜底")
        self.assertEqual(ord_ov["notify_departments"], ["生产技术部"])
        new_ticket = ord_ov["ticket"]
        self.assertTrue(new_ticket)

        # 7) live override with all relevant staff busy -> Agent 2 escalates & suggests standby recall EMP008
        r_ov_busy = self.client.post(
            "/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "file": "c.png",
                "day": "2026-12-20",
                "demo": False,
                "action": "override",
                "risk_code": "R03",
                "busy_ids": ["EMP007", "EMP011", "EMP012"],
                "note": "全员满载测试",
            },
        )
        self.assertEqual(r_ov_busy.status_code, 200)
        ord_busy = r_ov_busy.json["dispatch_order"]
        self.assertTrue(ord_busy["all_staff_busy"])
        self.assertEqual(ord_busy["dispatch_type"], "全员已派出·升级调度")
        self.assertIn("生产技术部", ord_busy["notify_departments"])
        self.assertIn("调度指挥中心", ord_busy["notify_departments"])
        self.assertTrue(any(p["id"] == "EMP008" for p in ord_busy["standby_recall"]))

        # 8) override with risk_code="" clears order (rejected=True, dispatch_order=None)
        r_ov_clear = self.client.post(
            "/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "file": "b.png",
                "day": "2026-12-20",
                "demo": False,
                "action": "override",
                "ticket": t2,
                "risk_code": "",
                "note": "确认无风险",
            },
        )
        self.assertEqual(r_ov_clear.status_code, 200)
        self.assertEqual(r_ov_clear.json["status_label"], "人工判定没问题")
        self.assertIsNone(r_ov_clear.json["dispatch_order"])

        orders = {o["order"]["ticket"]: o for o in self.client.get("/orders").json}
        self.assertEqual(len(orders), 3)
        self.assertTrue(orders[t1]["superseded"])
        self.assertTrue(orders[t2]["rejected"])
        self.assertEqual(orders[new_ticket]["order"]["person"]["id"], "EMP011")

        # Verify arbitrations audit table has all 5 persisted records
        with app.closing(app.db()) as con:
            arb_cnt = con.execute("SELECT COUNT(*) FROM arbitrations").fetchone()[0]
        self.assertEqual(arb_cnt, 5)

        # 9) demo=True override runs Agent 2 deterministically and does NOT persist to SQLite
        r_demo = self.client.post(
            "/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "file": "demo.png",
                "day": "2026-12-20",
                "demo": True,
                "action": "override",
                "risk_code": "R06",
                "staff": staff,
                "busy_ids": [],
            },
        )
        self.assertEqual(r_demo.status_code, 200)
        self.assertFalse(r_demo.json["persisted"])
        self.assertEqual(r_demo.json["dispatch_order"]["person"]["id"], "EMP001")
        with app.closing(app.db()) as con:
            arb_cnt_after = con.execute("SELECT COUNT(*) FROM arbitrations").fetchone()[0]
        self.assertEqual(arb_cnt_after, 5)

    def test_16_bbox_normalization_and_demo_annotations(self):
        # 1) [[x1,y1,x2,y2]] normal list
        self.assertEqual(app.normalize_bboxes({"bboxes": [[100, 200, 400, 600]]}), [[100, 200, 400, 600]])
        # 2) single [x1,y1,x2,y2] fallback + reversed coords + clamping
        self.assertEqual(app.normalize_bboxes({"bbox": [800, 1200, 200, -10]}), [[200, 0, 800, 1000]])
        # 3) 0..1 float normalized coords scaled to 0..1000
        self.assertEqual(app.normalize_bboxes({"bbox_2d": [[0.1, 0.2, 0.5, 0.8]]}), [[100, 200, 500, 800]])
        # 4) degenerate tiny box filtered out
        self.assertEqual(app.normalize_bboxes({"bboxes": [[100, 100, 102, 200], "bad", [1, 2]]}), [])

        # 5) arbitrate_vision preserves normalized bboxes & merges on R03 + R04 -> R05
        v = {
            "risks": [
                {"code": "R03", "evidence": "一般歪斜", "bboxes": [[100, 50, 300, 200]]},
                {"code": "R04", "evidence": "90度悬垂", "bboxes": [[500, 40, 700, 320]]},
            ],
            "uncertain": False,
        }
        out = app.arbitrate_vision(v, ["R03", "R04", "R05"])
        self.assertEqual([r["code"] for r in out["risks"]], ["R05"])
        self.assertEqual(out["risks"][0]["bboxes"], [[100, 50, 300, 200], [500, 40, 700, 320]])

        # 6) demo scan returns non-empty normalized 0..1000 bboxes for FALLBACK and R08
        for fname in ("FALLBACK_000000000006.jpg", "R08_000000000007.jpg"):
            res = self._scan(mode="demo", codes=tuple(app.RISKS.keys()), filename=fname)
            self.assertEqual(res.status_code, 200)
            a1_boxes = res.json["agent1"]["risks"][0]["bboxes"]
            a2_boxes = res.json["agent2"][0]["risk"]["bboxes"]
            self.assertTrue(len(a1_boxes) >= 1)
            self.assertEqual(a1_boxes, a2_boxes)
            for bx1, by1, bx2, by2 in a1_boxes:
                self.assertTrue(0 <= bx1 < bx2 <= 1000 and 0 <= by1 < by2 <= 1000)

        # 7) uncertain demo case marks uncertain=True with low confidence, normalized bbox, and holds back agent2 dispatch
        u_res = self._scan(mode="demo", codes=tuple(app.RISKS.keys()), filename="UNCERTAIN_000000000005.jpg")
        self.assertEqual(u_res.status_code, 200)
        self.assertTrue(u_res.json["agent1"]["uncertain"])
        self.assertEqual(u_res.json["agent1"]["risks"][0]["confidence"], "low")
        self.assertTrue(len(u_res.json["agent1"]["risks"][0]["bboxes"]) >= 1)
        self.assertEqual(u_res.json["agent2"], [])

    def test_17_bus_arbitration_multirole_and_todo_queue(self):
        # Build full 12-person roster matching official 值班表.csv structure
        full_csv = (
            ",".join(app.FIELDS)
            + "\n2026/12/20,EMP001,张伟,安全管理,一采区安全组,安全监察部,是"
            + "\n2026/12/20,EMP002,王芳,安全管理,二采区安全组,安全监察部,否"
            + "\n2026/12/20,EMP003,陈建国,安全管理,综采安全组,安全监察部,是"
            + "\n2026/12/20,EMP004,李强,机电维修,综采机电一队,机电运输部,是"
            + "\n2026/12/20,EMP005,刘洋,机电维修,综采机电二队,机电运输部,否"
            + "\n2026/12/20,EMP006,黄浩,机电维修,皮带运输检修班,机电运输部,是"
            + "\n2026/12/20,EMP007,陈杰,支护维护,支架维修一班,生产技术部,是"
            + "\n2026/12/20,EMP008,吴军,支护维护,支架维修二班,生产技术部,否"
            + "\n2026/12/20,EMP009,杨磊,一线人员,一班班组长,生产部,否"
            + "\n2026/12/20,EMP010,周敏,一线人员,二班班组长,生产部,否"
            + "\n2026/12/20,EMP011,赵刚,应急值班,全矿区应急组,调度指挥中心,是"
            + "\n2026/12/20,EMP012,孙涛,应急值班,矿井救援备勤组,调度指挥中心,是"
        ).encode("utf-8")
        people = app.roster_for_day(full_csv, date(2026, 12, 20))

        # 1) Dedup (2x R03) + Near-class upgrade (R01+R02 -> R02) + Priority preemption (R06 before R08) + uncertain held back
        events = [
            {"file": "f1_r06.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R06", "evidence": "倚靠", "confidence": "high"}]}},
            {"file": "f2_r03a.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R03", "evidence": "歪斜A", "confidence": "high"}]}},
            {"file": "f3_r03b.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R03", "evidence": "歪斜B", "confidence": "high"}]}},
            {"file": "f4_r01.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R01", "evidence": "2块", "confidence": "high"}]}},
            {"file": "f5_r02.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R02", "evidence": "3块", "confidence": "high"}]}},
            {"file": "f6_r08.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "摔倒", "confidence": "high"}]}},
            {"file": "f7_unc.jpg", "agent1": {"uncertain": True, "risks": [{"code": "R07", "evidence": "疑似翻越", "confidence": "low"}]}},
        ]
        res = self.client.post(
            "/batch/arbitrate",
            headers={"X-Mine": "1"},
            json={"day": "2026-12-20", "demo": True, "events": events, "staff": people},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json
        log_types = {l["type"] for l in body["bus_logs"]}
        self.assertIn("merge_upgrade", log_types)
        self.assertIn("dedup", log_types)
        self.assertIn("priority_preempt", log_types)
        self.assertEqual(body["uncertain_files"], ["f7_unc.jpg"])

        # High-risk R02 & R08 must precede mid-risk R03 & R06
        inc_codes = [i["code"] for i in body["incidents"]]
        self.assertEqual(inc_codes[:2], ["R02", "R08"])
        self.assertEqual(set(inc_codes[2:]), {"R03", "R06"})

        # R02 has 3 required roles (一线人员, 机电维修, 安全管理) -> all 3 dispatched; 生产部 notified
        inc_r02 = next(i for i in body["incidents"] if i["code"] == "R02")
        self.assertEqual(len(inc_r02["role_assignments"]), 3)
        self.assertEqual(set(a["role"] for a in inc_r02["role_assignments"]), {"一线人员", "机电维修", "安全管理"})
        self.assertIn("生产部", inc_r02["notify_departments"])

        # R03 merged 2 images into 1 incident with 1 role assignment
        inc_r03 = next(i for i in body["incidents"] if i["code"] == "R03")
        self.assertEqual(len(inc_r03["source_files"]), 2)
        self.assertEqual(len(inc_r03["role_assignments"]), 1)

        # Staff overview has 3 buckets & demo=True does not write orders SQLite
        ov = body["staff_overview"]
        self.assertEqual(
            len(ov["busy_staff"]) + len(ov["idle_staff"]) + len(ov["off_duty_staff"]),
            12,
        )
        self.assertEqual(self.client.get("/orders").json, [])

        # 2) Cross-image R03 (gp1.jpg) + R04 (gp2.jpg) must NOT fabricate R05 across separate images
        # (per risks.json R05 requires both anomalies in the SAME image); R04 (High) preempts R03 (Mid).
        r_gp = self.client.post(
            "/batch/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "day": "2026-12-20",
                "demo": True,
                "events": [
                    {"file": "gp1.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R03", "evidence": "一般"}]}},
                    {"file": "gp2.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R04", "evidence": "90度"}]}},
                ],
                "staff": people,
            },
        ).json
        self.assertEqual([i["code"] for i in r_gp["incidents"]], ["R04", "R03"])
        self.assertEqual(len(r_gp["incidents"][0]["role_assignments"]), 2)
        self.assertEqual(len(r_gp["incidents"][1]["role_assignments"]), 1)

        # 3) Exhaustion Todo queueing: 3x R06 + 1x R07 with only 2 安全管理 + 2 应急 -> must queue onto least-loaded & notify 安全监察部
        r_q = self.client.post(
            "/batch/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "day": "2026-12-20",
                "demo": True,
                "events": [
                    {"file": "b1.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R06", "evidence": "1"}]}},
                    {"file": "b2.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R07", "evidence": "2"}]}},
                    {"file": "b3.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R02", "evidence": "3"}]}},
                    {"file": "b4.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "4"}]}},
                    {"file": "b5.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R05", "evidence": "5"}]}},
                ],
                "staff": people,
            },
        ).json
        self.assertGreaterEqual(r_q["agent2_stats"]["queued_todos"], 1)
        depts = {d["department"] for d in r_q["dept_notifications"]}
        self.assertIn("生产部", depts)
        self.assertIn("安全监察部", depts)

    def test_18_detector_status_and_yolo_only_scan(self):
        import detector

        st = detector.detector_status()
        self.assertTrue(st["ready"], f"Detector not ready: {st}")
        self.assertLess(st["model_mb"], 50.0)
        cfg = self.client.get("/config").json
        self.assertTrue(cfg["yolo_ready"])

        with patch.dict(os.environ, {"MINE_API_KEY": "", "MINE_VISION_API_KEY": "", "MINE_ROUTER_API_KEY": ""}, clear=False):
            resp = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "yolo_only",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "offline.png"),
                },
            )
        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        body = resp.json
        self.assertEqual(body["yolo_mode"], "yolo_only")
        self.assertTrue(body["yolo"]["enabled"])
        self.assertIsNotNone(body["agent1"])

    def test_19_hybrid_fastpath_and_grey_escalation(self):
        # 1) Confident YOLO hazard -> fast-path (0 VLM calls, pixel-accurate YOLO boxes preserved)
        fake_yolo_fast = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 12.3,
            "detections": [
                {
                    "cls": 2,
                    "name": "gp_abnormal",
                    "conf": 0.88,
                    "xyxy": [100.0, 50.0, 300.0, 150.0],
                    "bbox_1000": [111, 222, 333, 444],
                }
            ],
            "grey_detections": [],
            "counts": {"gp_abnormal": 1},
            "inferred_scene": "guard_plate",
            "confident_scene": True,
            "proposed_risks": [
                {
                    "code": "R03",
                    "evidence": "YOLO 检出护帮板一般异常 1 处（最高置信度 0.88）",
                    "confidence": "high",
                    "max_conf": 0.88,
                    "bboxes": [[111, 222, 333, 444]],
                    "bbox_source": "yolo",
                }
            ],
        }
        with patch("app.detect_image_bytes", return_value=fake_yolo_fast), patch(
            "app.ask", side_effect=AssertionError("Fast-path must not call VLM")
        ), patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            resp = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "gp_test.png"),
                },
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json
        self.assertTrue(body["agent1_stats"]["vlm_skipped"])
        self.assertEqual(body["agent1"]["risks"][0]["code"], "R03")
        self.assertEqual(body["agent1"]["risks"][0]["bboxes"], [[111, 222, 333, 444]])

        # 2) Grey-zone YOLO candidate on confident scene -> escalates to Step 1B VLM (1 call, Step 1A skipped)
        fake_yolo_grey = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 11.0,
            "detections": [
                {
                    "cls": 1,
                    "name": "gp_normal",
                    "conf": 0.80,
                    "xyxy": [10.0, 10.0, 100.0, 100.0],
                    "bbox_1000": [50, 50, 300, 300],
                }
            ],
            "grey_detections": [
                {
                    "cls": 2,
                    "name": "gp_abnormal",
                    "conf": 0.32,
                    "xyxy": [100.0, 50.0, 300.0, 150.0],
                    "bbox_1000": [111, 222, 333, 444],
                }
            ],
            "counts": {"gp_normal": 1},
            "inferred_scene": "guard_plate",
            "confident_scene": True,
            "proposed_risks": [],
        }
        vlm_reply = json.dumps(
            {
                "visual_observations": "护帮板明显下垂歪斜",
                "risks": [
                    {
                        "code": "R03",
                        "evidence": "顶部护帮板歪斜",
                        "confidence": "high",
                        "bboxes": [[110, 220, 330, 440]],
                    }
                ],
                "uncertain": False,
                "summary": "护帮板异常",
            },
            ensure_ascii=False,
        )
        with patch("app.detect_image_bytes", return_value=fake_yolo_grey), patch(
            "app.ask", return_value=vlm_reply
        ) as mock_ask, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            resp2 = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "gp_grey.png"),
                },
            )
        self.assertEqual(resp2.status_code, 200)
        self.assertEqual(mock_ask.call_count, 1)
        self.assertEqual(mock_ask.call_args.kwargs.get("agent_role"), "vision")
        self.assertTrue(resp2.json["agent1_stats"]["router_skipped"])
        self.assertEqual(resp2.json["agent1"]["risks"][0]["code"], "R03")

        # 3) Zero-detection YOLO escalating to VLM with medium confidence -> uncertain=True
        fake_yolo_zero = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 9.5,
            "detections": [],
            "grey_detections": [],
            "counts": {},
            "inferred_scene": "other",
            "confident_scene": False,
            "proposed_risks": [],
        }
        route_reply = json.dumps(
            {
                "primary_scene": "large_coal",
                "visible_elements": {"conveyor_belt": True, "guard_plates": False, "miners": 0},
                "brief": "输送通道",
            },
            ensure_ascii=False,
        )
        med_vlm_reply = json.dumps(
            {
                "visual_observations": "疑似远处煤块",
                "risks": [{"code": "R01", "evidence": "远处疑似大块煤", "confidence": "medium", "bboxes": [[200, 300, 400, 500]]}],
                "uncertain": False,
                "summary": "疑似 R01",
            },
            ensure_ascii=False,
        )
        with patch("app.detect_image_bytes", return_value=fake_yolo_zero), patch(
            "app.ask", side_effect=[route_reply, med_vlm_reply]
        ) as mock_ask2, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            resp3 = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "zero_det.png"),
                },
            )
        self.assertEqual(resp3.status_code, 200)
        self.assertEqual(mock_ask2.call_count, 2)
        self.assertTrue(resp3.json["agent1"]["uncertain"])

    def test_20_hybrid_high_precision_yolo_safety_net(self):
        yolo_out = {
            "enabled": True,
            "version": "test-v1",
            "latency_ms": 10.0,
            "counts": {"miner_tumble": 1},
            "inferred_scene": "miner_behavior",
            "confident_scene": True,
            "proposed_risks": [
                {
                    "code": "R08",
                    "evidence": "YOLO 检出矿工摔倒 1 处（最高置信度 0.72）",
                    "confidence": "high",
                    "max_conf": 0.72,
                    "bboxes": [[55, 496, 297, 998]],
                    "bbox_source": "yolo",
                }
            ],
            "grey_detections": [],
        }
        vlm_vision = {"risks": [], "uncertain": False, "arbitration_notes": []}
        fused = app.fuse_yolo_and_vlm(vlm_vision, yolo_out, ["R06", "R07", "R08"])
        self.assertEqual([r["code"] for r in fused["risks"]], ["R08"])
        self.assertEqual(fused["risks"][0]["bboxes"], [[55, 496, 297, 998]])
        self.assertTrue(any("R08" in n for n in fused["arbitration_notes"]))

    def test_21_v42_compliance_and_bugfixes(self):
        from urllib.error import HTTPError

        # 1) arbitrate_vision preserves pre-existing arbitration_notes
        v_in = {
            "risks": [{"code": "R03", "evidence": "护帮板歪斜", "bboxes": [[10, 20, 100, 120]]}],
            "uncertain": False,
            "arbitration_notes": ["YOLO 高置信检出 R03，已兜底保留"],
        }
        v_out = app.arbitrate_vision(v_in, ["R03"])
        self.assertIn("YOLO 高置信检出 R03，已兜底保留", v_out["arbitration_notes"])

        # 2) infer() stops immediately on HTTPError 401 and retries 503 with backoff & clean prompt
        with patch.object(app, "ask", side_effect=HTTPError("http://x", 401, "Unauthorized", None, None)) as m401:
            res, logs = app.infer("BASE_PROMPT", lambda x: True, agent_role="dispatch")
            self.assertIsNone(res)
            self.assertEqual(m401.call_count, 1)
            self.assertEqual(logs, ["HTTPError 401"])

        prompts_seen = []

        def fake_503_then_ok(p, image=None, agent_role="vision"):
            prompts_seen.append(p)
            if len(prompts_seen) == 1:
                raise HTTPError("http://x", 503, "Service Unavailable", None, None)
            return json.dumps({"ok": True})

        with patch.object(app, "ask", side_effect=fake_503_then_ok), patch("app.time.sleep") as mock_sleep:
            res2, logs2 = app.infer("CLEAN_PROMPT", lambda x: x.get("ok") is True, agent_role="dispatch")
            self.assertEqual(res2, {"ok": True})
            self.assertEqual(len(logs2), 2)
            mock_sleep.assert_called_once()
            self.assertEqual(prompts_seen[0], "CLEAN_PROMPT")
            self.assertEqual(prompts_seen[1], "CLEAN_PROMPT")

        # 3) Live /batch/arbitrate calls Agent 2 once per incident EVEN when role has only 1 candidate (EMP007)
        people = app.roster_for_day(self.sample_csv.encode("utf-8"), date(2026, 12, 20))
        a2_reply = json.dumps(
            {
                "code": "R03",
                "assignments": [{"role": "支护维护", "id": "EMP007", "is_emergency_fallback": False}],
                "notify_departments": [],
                "reason": "支护维护 EMP007 今日在班且空闲，直接指派。",
                "action_plan": "立即核查护帮板铰接处受力状态，必要时闭锁支架并警戒。",
            },
            ensure_ascii=False,
        )
        events = [
            {"file": "gp1.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R03", "evidence": "一般歪斜"}]}},
        ]
        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False), patch.object(
            app, "ask", return_value=a2_reply
        ) as mock_a2:
            r_b1 = self.client.post(
                "/batch/arbitrate",
                headers={"X-Mine": "1"},
                json={"batch_id": "BATCH01", "day": "2026-12-20", "demo": False, "events": events, "staff": people},
            )
            self.assertEqual(r_b1.status_code, 200)
            self.assertEqual(mock_a2.call_count, 1)
            inc = r_b1.json["incidents"][0]
            self.assertIsNotNone(inc["agent2_raw"])
            self.assertEqual(inc["action_plan"], "立即核查护帮板铰接处受力状态，必要时闭锁支架并警戒。")
            self.assertEqual(r_b1.json["agent2_stats"]["valid_calls"], 1)
            self.assertEqual(r_b1.json["agent2_stats"]["total_calls"], 1)
            ticket1 = inc["role_assignments"][0]["ticket"]
            self.assertTrue(ticket1)

        # 4) persist_order=False in /arbitrate + re-running /batch/arbitrate with same batch_id -> ZERO duplicate orders
        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            r_arb = self.client.post(
                "/arbitrate",
                headers={"X-Mine": "1"},
                json={
                    "file": "u1.jpg",
                    "day": "2026-12-20",
                    "demo": False,
                    "persist_order": False,
                    "action": "override",
                    "risk_code": "R03",
                    "note": "人工复核确认为 R03",
                    "staff": people,
                },
            )
            self.assertEqual(r_arb.status_code, 200)
            self.assertIsNone(r_arb.json["dispatch_order"])
            self.assertEqual(len(self.client.get("/orders").json), 1)

        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False), patch.object(
            app, "ask", return_value=a2_reply
        ):
            r_b2 = self.client.post(
                "/batch/arbitrate",
                headers={"X-Mine": "1"},
                json={"batch_id": "BATCH01", "day": "2026-12-20", "demo": False, "events": events, "staff": people},
            )
            self.assertEqual(r_b2.status_code, 200)
            ticket2 = r_b2.json["incidents"][0]["role_assignments"][0]["ticket"]
            orders_after = self.client.get("/orders").json
            self.assertEqual(len(orders_after), 1)
            self.assertEqual(orders_after[0]["order"]["ticket"], ticket2)

        # 5) PATCH /orders/<ticket> persists completion status
        self.assertEqual(
            self.client.patch(f"/orders/{ticket2}", json={"completed": True}).status_code,
            403,
        )
        r_patch = self.client.patch(
            f"/orders/{ticket2}",
            headers={"X-Mine": "1"},
            json={"completed": True},
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertTrue(r_patch.json["completed"])
        self.assertTrue(self.client.get("/orders").json[0]["order"]["completed"])

        # 6) Placeholder / non-ASCII API key is sanitized to None (graceful offline degradation)
        with patch.dict(
            os.environ,
            {
                "MINE_API_KEY": "sk-请替换为你的阿里云百炼Key",
                "MINE_VISION_API_KEY": "",
                "MINE_ROUTER_API_KEY": "",
                "MINE_DISPATCH_API_KEY": "",
                "NVIDIA_NIM_API_KEY": "",
            },
            clear=False,
        ):
            self.assertIsNone(app.get_model_config("vision")["key"])
            self.assertIsNone(app.get_model_config("dispatch")["key"])
            self.assertFalse(self.client.get("/config").json["ready"])

    def test_22_v43_lazy_preprocess_and_coal_visual_verify(self):
        # 1) Confident non-coal YOLO fast-path (R03) skips encode_for_vlm completely
        fake_gp = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 10.0,
            "detections": [
                {
                    "cls": 2,
                    "name": "gp_abnormal",
                    "conf": 0.90,
                    "xyxy": [10.0, 10.0, 120.0, 100.0],
                    "bbox_1000": [50, 50, 400, 400],
                }
            ],
            "grey_detections": [],
            "counts": {"gp_abnormal": 1},
            "inferred_scene": "guard_plate",
            "confident_scene": True,
            "proposed_risks": [
                {
                    "code": "R03",
                    "evidence": "YOLO 检出护帮板一般异常 1 处（最高置信度 0.90）",
                    "confidence": "high",
                    "max_conf": 0.90,
                    "bboxes": [[50, 50, 400, 400]],
                    "bbox_source": "yolo",
                }
            ],
        }
        with patch("app.detect_image_bytes", return_value=fake_gp), patch(
            "app.encode_for_vlm", side_effect=AssertionError("Fast-path must skip encode_for_vlm")
        ), patch("app.ask", side_effect=AssertionError("Fast-path must not call VLM")), patch.dict(
            os.environ, {"MINE_API_KEY": "test-key"}, clear=False
        ):
            r_fast = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "gp_fast.png"),
                },
            )
        self.assertEqual(r_fast.status_code, 200)
        self.assertTrue(r_fast.json["preprocess"]["lazy_skipped"])
        self.assertFalse(r_fast.json["preprocess"]["enhanced"])
        self.assertTrue(r_fast.json["agent1_stats"]["vlm_skipped"])

        # 2) large_coal YOLO proposal routes to yolo_coal_visual_verify (1 VLM call, Step 1A skipped)
        fake_coal = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 11.2,
            "detections": [
                {
                    "cls": 0,
                    "name": "large_coal",
                    "conf": 0.58,
                    "xyxy": [200.0, 120.0, 260.0, 180.0],
                    "bbox_1000": [625, 500, 812, 750],
                }
            ],
            "grey_detections": [],
            "counts": {"large_coal": 1},
            "inferred_scene": "large_coal",
            "confident_scene": False,
            "proposed_risks": [
                {
                    "code": "R01",
                    "evidence": "YOLO 检出大块煤候选 1 处（最高置信度 0.58）",
                    "confidence": "high",
                    "max_conf": 0.58,
                    "bboxes": [[625, 500, 812, 750]],
                    "bbox_source": "yolo",
                }
            ],
        }
        vlm_clear = json.dumps(
            {
                "code": "CLEAR",
                "count": 0,
                "visual_observations": "红框内仅为碎煤与反光",
                "reason": "未见明显大块煤",
            },
            ensure_ascii=False,
        )
        with patch("app.detect_image_bytes", return_value=fake_coal), patch(
            "app.ask", return_value=vlm_clear
        ) as mock_clear, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            r_clear = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "coal_fp.png"),
                },
            )
        self.assertEqual(r_clear.status_code, 200)
        self.assertEqual(mock_clear.call_count, 1)
        self.assertEqual(r_clear.json["agent1_stats"]["cascade_path"], "yolo_coal_visual_verify")
        self.assertTrue(r_clear.json["agent1_stats"]["router_skipped"])
        self.assertEqual(r_clear.json["agent1"]["risks"], [])
        self.assertTrue(any("拦截误报" in n for n in r_clear.json["agent1"]["arbitration_notes"]))

        # 3) VLM confirms R02 -> preserves YOLO pixel-accurate bboxes
        vlm_r02 = json.dumps(
            {
                "code": "R02",
                "count": 3,
                "visual_observations": "多处明显大块煤突出",
                "reason": "存在 3 处以上独立大块煤",
            },
            ensure_ascii=False,
        )
        with patch("app.detect_image_bytes", return_value=fake_coal), patch(
            "app.ask", return_value=vlm_r02
        ) as mock_r02, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            r_ok = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "coal_tp.png"),
                },
            )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(mock_r02.call_count, 1)
        self.assertEqual(r_ok.json["agent1"]["risks"][0]["code"], "R02")
        self.assertEqual(r_ok.json["agent1"]["risks"][0]["bboxes"], [[625, 500, 812, 750]])

        # 4) High-risk R02 conflict guard: YOLO >= 3 large_coal dets + VLM CLEAR -> uncertain=True, held back from auto-dispatch
        fake_coal_r02 = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 11.5,
            "detections": [
                {"cls": 0, "name": "large_coal", "conf": 0.62, "xyxy": [10.0, 20.0, 40.0, 60.0], "bbox_1000": [100, 200, 200, 350]},
                {"cls": 0, "name": "large_coal", "conf": 0.58, "xyxy": [50.0, 20.0, 80.0, 60.0], "bbox_1000": [300, 200, 400, 350]},
                {"cls": 0, "name": "large_coal", "conf": 0.51, "xyxy": [90.0, 20.0, 120.0, 60.0], "bbox_1000": [500, 200, 600, 350]},
            ],
            "grey_detections": [],
            "counts": {"large_coal": 3},
            "inferred_scene": "large_coal",
            "confident_scene": False,
            "proposed_risks": [
                {
                    "code": "R02",
                    "evidence": "YOLO 检出大块煤候选 3 处（最高置信度 0.62）",
                    "confidence": "high",
                    "max_conf": 0.62,
                    "bboxes": [[100, 200, 200, 350], [300, 200, 400, 350], [500, 200, 600, 350]],
                    "bbox_source": "yolo",
                }
            ],
        }
        with patch("app.detect_image_bytes", return_value=fake_coal_r02), patch(
            "app.ask", return_value=vlm_clear
        ) as mock_conf, patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False):
            r_conf = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "enhance": "1",
                    "use_cache": "0",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "coal_conflict.png"),
                },
            )
        self.assertEqual(r_conf.status_code, 200)
        self.assertEqual(mock_conf.call_count, 1)
        self.assertTrue(r_conf.json["agent1"]["uncertain"])
        self.assertEqual(r_conf.json["agent1"]["risks"][0]["code"], "R02")
        self.assertEqual(r_conf.json["agent1"]["risks"][0]["confidence"], "low")
        self.assertEqual(len(r_conf.json["agent1"]["risks"][0]["bboxes"]), 3)
        self.assertEqual(r_conf.json["agent2"], [])
        self.assertTrue(any("冲突" in n for n in r_conf.json["agent1"]["arbitration_notes"]))

    def test_23_v432_camera_scope_dept_whitelist_and_vlm_verify_all(self):
        people = app.roster_for_day(self.sample_csv.encode("utf-8"), date(2026, 12, 20))

        # 1) Multi-camera R08 events (cam1/... vs cam2/...) must NEVER swallow each other into 1 ticket
        r_multi = self.client.post(
            "/batch/arbitrate",
            headers={"X-Mine": "1"},
            json={
                "day": "2026-12-20",
                "demo": True,
                "events": [
                    {"file": "cam1/tumble_a.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "1号面摔倒"}]}},
                    {"file": "cam1/tumble_b.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "1号面连拍"}]}},
                    {"file": "cam2/tumble_c.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "2号面摔倒"}]}},
                ],
                "staff": people,
            },
        ).json
        self.assertEqual(len(r_multi["incidents"]), 2)
        self.assertEqual(sorted(len(i["source_files"]) for i in r_multi["incidents"]), [1, 2])
        self.assertEqual(len({i["incident_key"] for i in r_multi["incidents"]}), 2)

        # 2) Negated job/department titles must not falsely match specialist or emergency staff
        neg_person = {"id": "EMP999", "name": "测试", "job": "非安全管理后勤", "dept": "非应急行政组", "parent": "综合部", "duty": True}
        self.assertFalse(app.matches_role(neg_person, "安全管理"))
        self.assertFalse(app.is_emergency(neg_person))

        # 3) Parent-department whitelist strips LLM-hallucinated departments in both route() and /batch/arbitrate
        hallucinated_a2 = json.dumps(
            {
                "id": "EMP001",
                "matched_role": "安全管理",
                "is_emergency_fallback": False,
                "notify_departments": ["生产部", "虚构总经理办"],
                "reason": "派给安全管理",
            },
            ensure_ascii=False,
        )
        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False), patch.object(
            app, "ask", return_value=hallucinated_a2
        ):
            ord_single = app.route({"code": "R08", "evidence": "摔倒"}, people, demo=False)
        self.assertEqual(ord_single["notify_departments"], ["生产部"])
        self.assertNotIn("虚构总经理办", ord_single["notify_departments"])

        hallucinated_batch_a2 = json.dumps(
            {
                "code": "R08",
                "assignments": [
                    {"role": "安全管理", "id": "EMP001", "is_emergency_fallback": False},
                    {"role": "班组长", "id": "EMP011", "is_emergency_fallback": True},
                ],
                "notify_departments": ["生产部", "幻觉外部局"],
                "reason": "协同指派",
                "action_plan": "立即停机救援。",
            },
            ensure_ascii=False,
        )
        with patch.dict(os.environ, {"MINE_API_KEY": "test-key"}, clear=False), patch.object(
            app, "ask", return_value=hallucinated_batch_a2
        ):
            r_wh = self.client.post(
                "/batch/arbitrate",
                headers={"X-Mine": "1"},
                json={
                    "day": "2026-12-20",
                    "demo": False,
                    "events": [{"file": "t1.jpg", "agent1": {"uncertain": False, "risks": [{"code": "R08", "evidence": "摔倒"}]}}],
                    "staff": people,
                },
            ).json
        self.assertEqual(r_wh["incidents"][0]["notify_departments"], ["生产部"])

        # 4) System/User message role isolation on dispatch prompt
        msgs = app._build_chat_messages(app.DISPATCH_PROMPT + '{"test":1}', None, "dispatch")
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])

        # 5) High-confidence R01 (1 coal block >= 0.65) + VLM CLEAR triggers conflict protection instead of silent wipe
        fake_hi_r01 = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 9.8,
            "detections": [
                {"cls": 0, "name": "large_coal", "conf": 0.72, "xyxy": [20.0, 30.0, 90.0, 95.0], "bbox_1000": [150, 250, 450, 600]}
            ],
            "grey_detections": [],
            "counts": {"large_coal": 1},
            "inferred_scene": "large_coal",
            "confident_scene": False,
            "proposed_risks": [
                {"code": "R01", "evidence": "大块煤1处", "confidence": "high", "max_conf": 0.72, "bboxes": [[150, 250, 450, 600]], "bbox_source": "yolo"}
            ],
        }
        vlm_clear = json.dumps({"code": "CLEAR", "count": 0, "visual_observations": "碎煤", "reason": "无大块煤"}, ensure_ascii=False)
        with patch("app.detect_image_bytes", return_value=fake_hi_r01), patch("app.ask", return_value=vlm_clear), patch.dict(
            os.environ, {"MINE_API_KEY": "test-key"}, clear=False
        ):
            r_r01_guard = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "use_cache": "0",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "coal_hi1.png"),
                },
            ).json
        self.assertTrue(r_r01_guard["agent1"]["uncertain"])
        self.assertEqual(r_r01_guard["agent1"]["risks"][0]["code"], "R01")

        # 6) MINE_VLM_VERIFY_ALL=1 forces full VLM verification even on non-coal YOLO detections while keeping YOLO safety net
        fake_r03 = {
            "enabled": True,
            "version": "test-v1",
            "imgsz": 960,
            "latency_ms": 9.0,
            "detections": [{"cls": 2, "name": "gp_abnormal", "conf": 0.85, "xyxy": [10.0, 10.0, 80.0, 80.0], "bbox_1000": [100, 100, 400, 400]}],
            "grey_detections": [],
            "counts": {"gp_abnormal": 1},
            "inferred_scene": "guard_plate",
            "confident_scene": True,
            "proposed_risks": [
                {"code": "R03", "evidence": "护帮板异常", "confidence": "high", "max_conf": 0.85, "bboxes": [[100, 100, 400, 400]], "bbox_source": "yolo"}
            ],
        }
        vlm_r03 = json.dumps({"visual_observations": "护帮板歪斜", "risks": [{"code": "R03", "evidence": "VLM复核确认歪斜", "confidence": "high"}], "uncertain": False}, ensure_ascii=False)
        with patch("app.detect_image_bytes", return_value=fake_r03), patch("app.ask", return_value=vlm_r03) as m_vlm_all, patch.dict(
            os.environ, {"MINE_API_KEY": "test-key", "MINE_VLM_VERIFY_ALL": "1"}, clear=False
        ):
            r_all = self.client.post(
                "/scan",
                headers={"X-Mine": "1"},
                data={
                    "mode": "live",
                    "yolo_mode": "hybrid",
                    "code": list(app.RISKS.keys()),
                    "day": "2026-12-20",
                    "use_cache": "0",
                    "skip_dispatch": "1",
                    "csv": (io.BytesIO(self.sample_csv.encode("utf-8")), "test.csv"),
                    "image": (self._make_img(size=(320, 240)), "gp_verify_all.png"),
                },
            ).json
        self.assertEqual(m_vlm_all.call_count, 1)
        self.assertFalse(r_all["agent1_stats"]["vlm_skipped"])
        self.assertEqual(r_all["agent1_stats"]["cascade_path"], "yolo_full_vlm_verify")
        self.assertEqual(r_all["agent1"]["risks"][0]["bboxes"], [[100, 100, 400, 400]])


if __name__ == "__main__":
    unittest.main()
