# ⌨️ Interactive Keyboard Review Tool - Quick Reference

## 🚀 Quick Start

```bash
# After AI labeling, launch keyboard review:
python src/review_labels_interactive.py \
  --in_csv data/labels/labels_gemini_suggested.csv \
  --out_csv data/labels/labels_labeled.csv
```

---

## 🎯 What You'll See

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Comment 1/600 (0.2% complete)
Progress: [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
Reviewed: 0 | Changed: 0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Comment:
  This policy is absolutely necessary for our
  country's future. I fully support it.

🤖 AI Suggestion: 🟢 SUPPORT (Confidence: 92.5%)
Current Label: 🟢 SUPPORT

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Controls:
  [j] Support  [k] Oppose  [l] Neutral  [Enter] Keep AI
  [b] Back  [s] Save  [q] Quit & Save
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Your choice: _
```

---

## ⌨️ Keyboard Shortcuts

| Key | Action | When to Use |
|-----|--------|-------------|
| **`Enter`** | Keep AI label | AI is correct (fastest!) |
| **`j`** | Label as SUPPORT | Comment supports/agrees |
| **`k`** | Label as OPPOSE | Comment opposes/disagrees |
| **`l`** | Label as NEUTRAL | Factual/unclear stance |
| **`b`** | Go back | Undo previous change |
| **`s`** | Save progress | Manual save (also auto-saves) |
| **`q`** | Quit & save | Take a break |

---

## 💡 Workflow Tips

### 1. **Trust High-Confidence AI (>85%)**
```
🤖 AI: 🟢 SUPPORT (92.5%)
→ Read comment → Looks right → Press Enter (1 second!)
```

### 2. **Review Low-Confidence AI (<70%)**
```
🤖 AI: 🟡 NEUTRAL (65.3%)
→ Read carefully → Might need correction → Press j/k/l
```

### 3. **Use Keyboard Only (No Mouse!)**
```
❌ Don't: Reach for mouse to click
✅ Do: Keep fingers on j/k/l/Enter keys
```

### 4. **Take Breaks Every 100 Comments**
```
After 100: Press 'q' → Save → Stretch → Resume
Quality drops when tired!
```

### 5. **Undo Mistakes Immediately**
```
Oops, pressed wrong key!
→ Press 'b' to go back
→ Correct the label
```

---

## 🎨 Color Codes

| Color | Label | Emoji |
|-------|-------|-------|
| 🟢 Green | SUPPORT | Agrees/endorses |
| 🔴 Red | OPPOSE | Disagrees/criticizes |
| 🟡 Yellow | NEUTRAL | Factual/unclear |

---

## 📊 Progress Tracking

### Progress Bar
```
Progress: [████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
           ↑ Completed    ↑ Remaining
```

### Statistics
```
Reviewed: 157  ← How many you've looked at
Changed: 23    ← How many you corrected (15% change rate)
```

---

## 💾 Auto-Save Features

### Saves Every 10 Comments
```
Comment 10/600 → Auto-saved ✅
Comment 20/600 → Auto-saved ✅
Comment 30/600 → Auto-saved ✅
```

### Manual Save Anytime
```
Press 's' → Saves immediately
Useful before taking breaks
```

### Resume From Where You Left
```
Quit at comment 150 → Resume → Start at comment 151
All progress preserved!
```

---

## 🎯 Labeling Decision Tree

```
Read comment
    ↓
Does it express opinion?
    ↓
  YES ─────────────────→ What opinion?
    |                        ↓
    |                   Agrees/Supports? → Press 'j' (SUPPORT)
    |                   Disagrees/Opposes? → Press 'k' (OPPOSE)
    |
  NO ──────────────────→ Press 'l' (NEUTRAL)
```

---

## ⚡ Speed Optimization

### Average Time Per Comment:
- **High-quality review:** 5-7 seconds
- **AI-confident (>85%):** 2-3 seconds
- **Ambiguous cases:** 10-15 seconds

### 600 Comments Estimated Time:
```
Scenario 1: 70% AI-confident (420 fast, 180 slow)
→ (420 × 3s) + (180 × 10s) = 1,260s + 1,800s = 51 minutes

Scenario 2: 50% AI-confident (300 fast, 300 slow)
→ (300 × 3s) + (300 × 10s) = 900s + 3,000s = 65 minutes

Realistic: 1-2 hours total (with breaks)
```

---

## 🔧 Troubleshooting

### Issue: Keys not working
**Solution:** Terminal might not support single-key input
- Fallback: Tool will ask you to type and press Enter
- Still works, just slightly slower

### Issue: Colors not showing
**Solution:** Terminal doesn't support ANSI colors
- Labels still work (just no colors)
- Use emoji to distinguish (🟢🔴🟡)

### Issue: Accidentally pressed wrong key
**Solution:** Press 'b' to go back
- Previous comment loads
- Correct the label
- Continue from there

### Issue: Need to stop mid-review
**Solution:** Press 'q' to quit gracefully
- Prompts to save
- Resume later from same point

---

## 📈 Quality Metrics

### Track Your Change Rate:
```
Changed: 50 / Reviewed: 600 = 8.3% change rate
→ Good! AI is 91.7% accurate
→ High confidence in AI suggestions

Changed: 200 / Reviewed: 600 = 33% change rate
→ AI struggling on your data
→ More careful review needed
```

### Target Metrics:
- **Change rate < 15%:** AI is reliable, fast review
- **Change rate 15-30%:** AI is decent, moderate review
- **Change rate > 30%:** AI struggling, full review needed

---

## 🎓 Best Practices

### 1. **Batch Similar Tasks**
```
First pass: Accept all high-confidence AI (>90%)
Second pass: Review uncertain ones (<70%)
```

### 2. **Use Keyboard Muscle Memory**
```
Support = j (left)
Oppose = k (middle)
Neutral = l (right)
Keep = Enter (thumb)
```

### 3. **Focus on One Comment at a Time**
```
Don't: Think about how many left
Do: Focus on current comment quality
```

### 4. **Set Time Goals**
```
Goal: 100 comments per hour
→ Break after each 100
→ 6 breaks for 600 comments
```

### 5. **Review Consistency**
```
Every 50 comments: Ask yourself
"Am I being consistent with my criteria?"
```

---

## 🏆 Efficiency Comparison

| Method | Time | Clicks/Keys | Errors |
|--------|------|-------------|--------|
| **Excel/CSV editing** | 3-4 hours | 1,800+ | High (fatigue) |
| **Keyboard UI** | 1-2 hours | 600-900 | Low (focused) |
| **Speedup** | **2x faster!** | **50% less!** | **Better!** |

---

## 🎉 After Completion

### You'll see summary:
```
🎉 Review Complete!

Statistics:
  Total comments: 600
  Reviewed: 600
  Labels changed: 87 (14.5%)
  Time spent: 1h 23m
  Average time per comment: 8.3s

Label Distribution:
  🟢 Support: 198 (33.0%)
  🔴 Oppose: 203 (33.8%)
  🟡 Neutral: 199 (33.2%)

Output saved to: data/labels/labels_labeled.csv
Ready for training! 🚀
```

### Next Steps:
```bash
# Verify labels
python -c "import pandas as pd; df = pd.read_csv('data/labels/labels_labeled.csv'); print(df['label'].value_counts())"

# Start training!
python src/train_baseline.py --labeled_csv data/labels/labels_labeled.csv ...
```

---

## 📞 Need Help?

**Issue not listed here?**
- Check: `FULL_PRODUCTION_RUN.md` (main guide)
- Check: `AI_LABELING_GUIDE.md` (AI details)
- Run: `python src/review_labels_interactive.py --help`

**Happy labeling!** ⚡🎯
