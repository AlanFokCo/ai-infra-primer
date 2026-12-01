import importlib.util, unittest, pathlib
spec = importlib.util.spec_from_file_location("rg", pathlib.Path(__file__).parent / "rewrite-gate.py")
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)

class R2Gate(unittest.TestCase):
    def test_formula_numbers_sequence(self):
        self.assertEqual(rg.formula_numbers("$$a \\qquad (1)$$\n$$b \\qquad (2)$$"), [1, 2])
    def test_xref_set_dedup_ok(self):
        self.assertEqual(rg.xref_set("见 1.2 与 1.2，延迟 40.7"), rg.xref_set("见 1.2，延迟 40.7"))
    def test_xref_set_drop_detected(self):
        self.assertNotEqual(rg.xref_set("延迟 40.7 cycles"), rg.xref_set("延迟很低"))
    def test_xref_set_keeps_eq_and_section(self):
        self.assertIn("式 (3)", rg.xref_set("由 式 (3) 得"))
        self.assertTrue(any("2.1" in x for x in rg.xref_set("见 §2.1")))
    def test_section_keys_text_free(self):
        self.assertEqual(rg.section_keys("## 1. 旧标题\n### 1.1 甲"), rg.section_keys("## 1. 新标题\n### 1.1 乙"))
    def test_section_keys_number_change_detected(self):
        self.assertNotEqual(rg.section_keys("## 1. 甲"), rg.section_keys("## 2. 甲"))
    def test_section_keys_count_order(self):
        self.assertNotEqual(rg.section_keys("## 1. 甲\n## 总结"), rg.section_keys("## 1. 甲"))
    def test_references_link_count_drop_detected(self):
        old = "见官方文档 [C](../references.md) 与微基准 [B](../references.md)。"
        cur = "见官方文档 [C](../references.md)。"  # 删掉一条非 arXiv 引用链接
        self.assertEqual(rg.link_count(old), 2)
        self.assertEqual(rg.link_count(cur), 1)
        self.assertNotEqual(rg.link_count(old), rg.link_count(cur))
        # 链接文字自由重写不影响链接数
        self.assertEqual(rg.link_count(old), rg.link_count("见官方资料 [C](../references.md) 与实测 [B](../references.md)。"))
