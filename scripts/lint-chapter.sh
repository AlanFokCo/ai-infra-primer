#!/usr/bin/env bash
# usage: bash scripts/lint-chapter.sh <models|training|inference|gpu|cluster>/<part-dir>/<chapter-file>.md
set -u
f="$1"; fail=0
# 1. AI 味禁令词
if grep -nE "在当今|值得注意的是|综上所述|总的来说|众所周知|让我们一|随着.*快速发展" "$f"; then echo "FAIL: 禁令措辞"; fail=1; fi
# 2. 模板小节齐全
for s in "## 总结" "## 练习" "## 参考"; do grep -qF "$s" "$f" || { echo "FAIL: 缺 $s"; fail=1; }; done
# 3. metadata 块（前 8 行内存在 > 引用行）
head -8 "$f" | grep -q "^> " || { echo "FAIL: 缺 metadata 块"; fail=1; }
# 4. 正文出现的 arXiv ID 必须在本维度 references.md 有条目（按路径首段选维度）
case "$f" in
  models/*)   refs="models/references.md" ;;
  training/*) refs="training/references.md" ;;
  inference/*) refs="inference/references.md" ;;
  gpu/*)      refs="gpu/references.md" ;;
  cluster/*)  refs="cluster/references.md" ;;
  *)          refs="" ;;
esac
if [ -n "$refs" ]; then
  if [ ! -f "$refs" ]; then echo "FAIL: 维度 references 文件不存在 $refs"; fail=1; fi
  for id in $(grep -oE "arXiv:[0-9]{4}\.[0-9]{4,5}" "$f" | sed 's/arXiv://' | sort -u); do
    grep -q "$id" "$refs" || { echo "FAIL: $refs 缺 $id"; fail=1; }
  done
fi
# 5. 证据等级标注存在
grep -qE "\[(A|B|C|W)\]|教学参照" "$f" || { echo "FAIL: 无证据等级标注"; fail=1; }
# 6. \$\$ 定界符配平
n=$(grep -o '\$\$' "$f" | wc -l | tr -d ' '); [ $((n % 2)) -eq 0 ] || { echo "FAIL: \$\$ 不配平"; fail=1; }
# 7. GitHub 渲染陷阱（STYLE_GUIDE §3，2026-11-13 实测确认）：剥掉代码围栏与受保护的 $`...`$ 形式再查
#    注意：本检查剥掉 display 块，仅覆盖行内/正文；display 块内反转义陷阱（\, \! \; \: \{ \} \| \% \#）
#    由 check 8 的 lint-math-boundary.py rescape 规则覆盖（W5 advisory，2026-11-24 补）。
tmp=$(awk '/^```/{x=!x;next} !x' "$f" | awk '/^[[:space:]]*\$\$[[:space:]]*$/{d=!d;next} !d' | sed -e 's/\$\$[^$]*\$\$//g' -e 's/\$`[^`]*`\$//g')
for pat in '\{' '\}' '\,' '\;' '\!' '\%' '\#'; do
  echo "$tmp" | grep -nF "$pat" >/dev/null && { echo "FAIL: 含反转义陷阱写法 ${pat} （§3 映射表替代）"; fail=1; }
done
echo "$tmp" | grep -nF '\|' | grep -vE ':\s*\|' >/dev/null && { echo "FAIL: 非表格行含 \|（改用 \Vert）"; fail=1; }
echo "$tmp" | grep -nF 'operatorname*' >/dev/null && { echo "FAIL: \operatorname* 星号变体被 GitHub 禁用（用 \operatorname）"; fail=1; }
echo "$tmp" | grep -nE "[}')]_" >/dev/null && { echo "FAIL: 标点后 _ 强调冲突（行内公式用 \$\`...\`\$ 包裹）"; fail=1; }
# 8. 行内公式边界规则（STYLE_GUIDE §3，2026-11-13 二轮实测）：开口/闭口 flanking、内容首尾空格、行内矩阵环境、表格内裸 |、区间合并写法
if command -v python3 >/dev/null 2>&1; then
  python3 "$(dirname "$0")/lint-math-boundary.py" "$f" || fail=1
fi
# 9. R2 退役黑话闸门（STYLE_GUIDE §9，2026-12-07 W-C 清零后启用）：章节正文不得含退役电报体。
#    合法词（账面/账单）不在闸门词表；历史裁定记录在 README/references，不在本检查范围。
if grep -nE "走读|口径|收编|对账|白送|章脊|锁死|表外不再换|recap|沿 [0-9]+\.[0-9]+|带宽账|延迟账|传输账|利用率账|统一账|消息量账|参数账|内存账|显存账|排队账|系统账|性能账|格式账|并发账|的账|一笔账" "$f"; then
  echo "FAIL: R2 退役黑话（§9 替换表择一改写）"; fail=1
fi
[ "$fail" -eq 0 ] && echo "LINT OK: $f"
exit $fail
