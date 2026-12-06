#!/usr/bin/env bash
# R2 退役黑话普查（report-only，STYLE_GUIDE §9 R2 表）。
# 用法：bash scripts/sweep-r2-jargon.sh [维度...]   （缺省 = 五维度）
# 输出逐词 occ/lines/ch 与文件清单；退出码恒 0（闸门化待 W-C rollout 完成后并入 lint）。
# 范围：章节正文（排除 README/references）+ 注册图图注渲染文本（site/scripts/lib/figures/*.mjs 的 cap/title/label 行）。
set -u
cd "$(dirname "$0")/.." || exit 1
DIMS=${*:-"models training inference gpu cluster"}
WORDS="走读 口径 收编 对账 白送 章脊"
total=0
for w in $WORDS; do
  occ=0; lines=0; ch=0
  for d in $DIMS; do
    o=$(grep -o "$w" "$d"/*/[0-9]*.md 2>/dev/null | wc -l | tr -d ' ')
    l=$(grep -l "$w" "$d"/*/[0-9]*.md 2>/dev/null | wc -l | tr -d ' ')
    occ=$((occ+o)); ch=$((ch+l))
  done
  lines=$(grep -c "$w" $DIMS/*/[0-9]*.md 2>/dev/null | grep -v ':0' | wc -l | tr -d ' ')
  echo "$w: occ=$occ files=$ch"
  total=$((total+occ))
done
# recap 全形式（前置/后置/裸）与 沿 N.N
r=$(grep -oE 'recap [0-9]+\.[0-9]+|[0-9]+\.[0-9]+ recap|recap|沿 [0-9]+\.[0-9]+' $DIMS/*/[0-9]*.md 2>/dev/null | wc -l | tr -d ' ')
echo "recap/沿: occ=$r"
total=$((total+r))
# 账族（排除合法词：账面/账单/记账？按 R2 表「账/收一笔账/带宽账/延迟账」裸账语义需人工判；此处报含「账」行供裁定）
z=$(grep -o '账' $DIMS/*/[0-9]*.md 2>/dev/null | wc -l | tr -d ' ')
echo "账(含合法词,需人工判): occ=$z"
echo "图注渲染文本（cap/title/label/zone 行）:"
grep -nE "(cap|title|label|zone|sealNote|sealCallout)\(" site/scripts/lib/figures/*.mjs 2>/dev/null | grep -E '走读|口径|对账|收编|白送' | sed 's/:.*cap(/: cap(/' | head -40
echo "TOTAL(不含账族人工判): $total"
exit 0
