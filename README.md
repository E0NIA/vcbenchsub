# 📊 Gemini Pipeline Comparison

## 🧾 Quick Summary on the Different Implementations

### 🔹 Base Gemini Pipeline
Simple baseline prompt makes gemini 3 flash act as VC, success rate of startups is 9%, and features to look.  

---

### 🔹 Few Shot Approach
Instead of obvious heuristic, includes 4 examples one success and 3 failure to simulate low chances.  

---

### 🔹 Base Gemini Recall Favoring
Gemini Flash emphasizes more on the success rate being low, and ends up overly cautious with it's prediction. Hence bumping up the success rate to 20%, ends up in recall boost by 7% and public f1 score increases by 1%.  

---

### 🔹 Dynamic Approach *(needs refinement, in progress)*
Instead of hard coded heuristic, this approach aims to do incontext learning with public train, updating markdown after every N observations to refine its metric for deciding whether a founder will have success.  

---

## 📈 Performance Comparison

| Method      | Precision (Public) | Accuracy (Public) | Recall (Public) | F1 Score (Public) | Precision (Private) | Accuracy (Private) | Recall (Private) | F1 Score (Private) |
|-------------|------------------:|------------------:|----------------:|------------------:|-------------------:|-------------------:|-----------------:|-------------------:|
| **Dynamic** | 0.57              | 0.91              | 0.027           | 0.1165            | —                  | —                  | —                | —                  |
| **Base**    | 0.31              | 0.89              | 0.16            | 0.26              | 0.3938             | 0.8996             | 0.2025           | 0.3291             |
| **Recall+** | 0.289             | 0.878             | 0.23            | 0.27              | 0.3209             | 0.8864             | 0.2346           | 0.2980             |
| **Few Shot**| 0.27              | 0.87              | 0.20            | 0.25              | —                  | —                  | —                | —                  |

---

## 🧠 Key Takeaways (Optional Add-On)
- **Dynamic** has the highest precision but extremely low recall → very selective.
- **Recall+** improves recall and F1 slightly over base.
- **Few Shot** provides balanced but slightly weaker performance.
- **Base** remains a strong simple baseline.
