"""Streamlit app: Random Forest classification on the sample student dataset."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import model as m

st.set_page_config(page_title="Student Pass Predictor", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Training model...")
def get_run(n_estimators, max_depth, test_size, random_state):
    return m.train(n_estimators, max_depth, test_size, random_state)


# ---------------- Sidebar: hyperparameters ----------------
st.sidebar.header("⚙️ Model settings")
n_estimators = st.sidebar.slider("Number of trees (n_estimators)", 10, 500, 100, step=10)
depth_opt = st.sidebar.select_slider(
    "Max depth", options=["None", 2, 3, 4, 5, 6, 8, 10], value="None"
)
max_depth = None if depth_opt == "None" else int(depth_opt)
test_size = st.sidebar.select_slider(
    "Test size", options=[0.125, 0.25, 0.375, 0.5], value=0.25,
    help="The dataset has only 8 rows, so 0.25 means 2 test samples.",
)
random_state = st.sidebar.number_input("Random state", 0, 9999, 42)

run = get_run(n_estimators, max_depth, test_size, int(random_state))
rf = run["model"]
df = m.load_data()

# ---------------- Header ----------------
st.title("🎓 Student Pass Predictor")
st.caption("Random Forest classifier trained on the sample student dataset "
           "(study hours + attendance → pass / fail).")

tab_predict, tab_data, tab_perf = st.tabs(["🔮 Predict", "📊 Dataset", "📈 Model performance"])

# ---------------- Predict tab ----------------
with tab_predict:
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Enter student details")
        hours = st.slider("Study hours per day", 0.0, 10.0, 6.0, 0.5)
        attendance = st.slider("Attendance (%)", 50, 100, 78)
        label, p_pass = m.predict_one(rf, hours, attendance)

        if label == 1:
            st.success(f"✅ Prediction: **PASS**  (probability {p_pass:.0%})")
        else:
            st.error(f"❌ Prediction: **FAIL**  (probability of passing {p_pass:.0%})")
        st.progress(p_pass, text=f"P(Pass) = {p_pass:.2f}")

        st.subheader("Feature importance")
        imp = pd.Series(rf.feature_importances_, index=m.FEATURES, name="Importance")
        st.bar_chart(imp)

    with right:
        st.subheader("Where this student sits")
        hh, aa, zz = m.decision_grid(rf)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        cs = ax.contourf(hh, aa, zz, levels=20, cmap="RdYlGn", alpha=0.75, vmin=0, vmax=1)
        fig.colorbar(cs, ax=ax, label="P(Pass)")
        passed, failed = df[df.Pass == 1], df[df.Pass == 0]
        ax.scatter(passed.Hours, passed.Attendance, c="darkgreen", marker="o",
                   edgecolor="white", s=70, label="Pass (data)")
        ax.scatter(failed.Hours, failed.Attendance, c="darkred", marker="s",
                   edgecolor="white", s=70, label="Fail (data)")
        ax.scatter([hours], [attendance], c="gold", marker="*", s=300,
                   edgecolor="black", label="New student")
        ax.set_xlabel("Hours"); ax.set_ylabel("Attendance (%)")
        ax.legend(loc="lower right", fontsize=8)
        st.pyplot(fig)

# ---------------- Dataset tab ----------------
with tab_data:
    st.subheader("Sample dataset")
    st.dataframe(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Pass", int((df.Pass == 1).sum()))
    c3.metric("Fail", int((df.Pass == 0).sum()))
    st.markdown(f"**Training samples:** {len(run['X_train'])} &nbsp;|&nbsp; "
                f"**Testing samples:** {len(run['X_test'])}")
    with st.expander("Train / test split"):
        st.write("Train"); st.dataframe(run["X_train"].assign(Pass=run["y_train"]))
        st.write("Test"); st.dataframe(run["X_test"].assign(Pass=run["y_test"]))

# ---------------- Performance tab ----------------
with tab_perf:
    st.subheader("Test-set metrics")
    met = run["metrics"]
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{met['accuracy']:.2f}")
    cols[1].metric("Precision", f"{met['precision']:.2f}")
    cols[2].metric("Recall", f"{met['recall']:.2f}")
    cols[3].metric("F1 score", f"{met['f1']:.2f}")

    st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(
        pd.DataFrame(met["confusion_matrix"],
                     index=["Actual Fail", "Actual Pass"],
                     columns=["Pred Fail", "Pred Pass"])
    )
    res = run["X_test"].copy()
    res["Actual"] = run["y_test"]; res["Predicted"] = run["y_pred"]
    st.markdown("**Test predictions**"); st.dataframe(res)
    st.info("⚠️ With only 8 rows the test set is tiny, so these metrics are for "
            "demonstration and not a reliable estimate of real-world performance.")
