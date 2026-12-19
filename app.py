"""
Savings-Account Behaviour Groups (Project 6B, Unsupervised Learning)
--------------------------------------------------------------------
ONE FILE does everything:
  1. Creates simulated savings accounts (500 rows, seed 42): 3 hidden groups
     + 10 deliberately odd accounts (outliers)
  2. Scales the inputs and runs k-means for k = 2..8
  3. Elbow (inertia) + silhouette score -> picks k
  4. Names each group from its column averages
  5. Distance of every account to its cluster centre; the 2% with the
     largest distance are flagged "unusual"
  6. PCA plot with unusual accounts marked
  7. Checks how many of the 10 planted odd accounts were caught
  8. Streamlit app: enter an account -> group name + "Looks usual" / "Unusual"

Run locally :  pip install -r requirements.txt
               streamlit run app.py
Streamlit Cloud: upload app.py + requirements.txt to GitHub, main file = app.py

All data is SIMULATED. "Unusual" only means "far from its group". It never
means "suspicious" or "fraud".
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

SEED = 42
K_CHOSEN = 3                 # 3 hidden groups, so 3 is the expected answer
FLAG_SHARE = 0.02            # flag the 2% of accounts farthest from their centre
FEATURES = ["avg_balance", "monthly_deposits", "monthly_withdrawals",
            "upi_transactions", "atm_visits"]

PRODUCT_IDEAS = {
    "salaried saver": "Idea: a recurring-deposit or higher-interest savings product.",
    "daily-spend user": "Idea: a UPI-linked account with cashback and low balance fees.",
    "cash-heavy user": "Idea: a card/ATM package with free withdrawals and a nearby-ATM map.",
}


# ------------------------- 1. create the data ---------------------------
def make_data(seed=SEED):
    """3 hidden groups (490 accounts) + 10 planted odd accounts = 500 rows."""
    rng = np.random.default_rng(seed)
    groups = {
        # name: (n, [(mean, std) for each feature])
        "salaried saver":   (165, [(120000, 30000), (10, 2), (4, 2),   (15, 8),  (2, 1)]),
        "daily-spend user": (165, [(15000, 6000),   (5, 2),  (20, 5),  (60, 15), (2, 1)]),
        "cash-heavy user":  (160, [(40000, 15000),  (6, 2),  (18, 5),  (8, 5),   (10, 2)]),
    }
    parts = []
    for name, (n, params) in groups.items():
        cols = [rng.normal(m, s, n) for (m, s) in params]
        df = pd.DataFrame(np.column_stack(cols), columns=FEATURES)
        df["hidden_group"] = name
        parts.append(df)

    # 10 deliberately odd accounts: 6 with a very high balance and NO activity,
    # 4 with extreme activity on a tiny balance
    dormant = pd.DataFrame({
        "avg_balance": rng.uniform(430000, 500000, 6),
        "monthly_deposits": 0, "monthly_withdrawals": 0,
        "upi_transactions": 0, "atm_visits": 0})
    frantic = pd.DataFrame({
        "avg_balance": rng.uniform(1000, 5000, 4),
        "monthly_deposits": rng.uniform(26, 30, 4),
        "monthly_withdrawals": rng.uniform(34, 40, 4),
        "upi_transactions": rng.uniform(88, 100, 4),
        "atm_visits": rng.uniform(12, 15, 4)})
    odd = pd.concat([dormant, frantic], ignore_index=True)
    odd["hidden_group"] = "planted odd account"
    parts.append(odd)

    data = pd.concat(parts, ignore_index=True)
    data["avg_balance"] = data["avg_balance"].clip(1000, 500000)
    data["monthly_deposits"] = data["monthly_deposits"].clip(0, 30).round()
    data["monthly_withdrawals"] = data["monthly_withdrawals"].clip(0, 40).round()
    data["upi_transactions"] = data["upi_transactions"].clip(0, 100).round()
    data["atm_visits"] = data["atm_visits"].clip(0, 15).round()
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def name_clusters(centers):
    """Name each cluster from its average values (works when k = 3)."""
    k = len(centers)
    if k != 3:
        return {i: f"Group {i}" for i in range(k)}
    names, left = {}, set(range(k))
    i = centers.loc[list(left), "atm_visits"].idxmax()
    names[i] = "cash-heavy user"; left.remove(i)
    i = centers.loc[list(left), "upi_transactions"].idxmax()
    names[i] = "daily-spend user"; left.remove(i)
    names[left.pop()] = "salaried saver"
    return names


# ------------------- 2-7. train everything (cached) ---------------------
@st.cache_resource
def train():
    data = make_data()
    is_planted = (data["hidden_group"] == "planted odd account").to_numpy()

    scaler = StandardScaler()
    X = scaler.fit_transform(data[FEATURES])

    ks, inertias, sils, fitted = list(range(2, 9)), [], [], {}
    for k in ks:
        m = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(X)
        fitted[k] = m
        inertias.append(m.inertia_)
        sils.append(silhouette_score(X, m.labels_))

    km = fitted[K_CHOSEN]
    data["cluster"] = km.labels_
    centers = data.groupby("cluster")[FEATURES].mean().round(1)
    names = name_clusters(centers)
    centers["name"] = centers.index.map(names)
    data["group"] = data["cluster"].map(names)

    # distance of each account to ITS cluster centre (in scaled units)
    dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    threshold = float(np.quantile(dist, 1 - FLAG_SHARE))   # top 2% farthest
    unusual = dist > threshold
    data["distance"] = dist
    data["unusual"] = unusual

    pca = PCA(n_components=2, random_state=SEED)
    pts = pca.fit_transform(X)

    return {
        "data": data, "scaler": scaler, "km": km, "names": names,
        "ks": ks, "inertias": inertias, "sils": sils,
        "sil": float(sils[ks.index(K_CHOSEN)]), "centers": centers,
        "threshold": threshold, "n_flagged": int(unusual.sum()),
        "n_planted": int(is_planted.sum()),
        "caught": int((unusual & is_planted).sum()),
        "pca": pca, "pts": pts, "is_planted": is_planted,
    }


# ------------------------------- the app --------------------------------
def main():
    # safety guard: if main() is accidentally called twice, do nothing the 2nd time
    if globals().get("_ALREADY_RAN"):
        return
    globals()["_ALREADY_RAN"] = True

    st.set_page_config(page_title="Savings-Account Behaviour Groups", page_icon="🏦")
    st.title("🏦 Savings-Account Behaviour Groups")
    st.caption("Groups savings-account holders by how they use the account and flags "
               "accounts that fit no group. Simulated data, for teaching only.")

    b = train()
    tab_app, tab_model = st.tabs(["Check an account", "How the model works"])

    # ---------------------------- app tab -------------------------------
    with tab_app:
        c1, c2 = st.columns(2)
        bal = c1.number_input("Average balance (Rs)", 1000, 500000, 50000,
                              step=1000, key="bal")
        dep = c2.slider("Monthly deposits", 0, 30, 6, key="dep")
        wd = c1.slider("Monthly withdrawals", 0, 40, 10, key="wd")
        upi = c2.slider("UPI transactions per month", 0, 100, 20, key="upi")
        atm = st.slider("ATM visits per month", 0, 15, 2, key="atm")

        if st.button("Check account", type="primary", key="check"):
            row = pd.DataFrame([[bal, dep, wd, upi, atm]], columns=FEATURES)
            xs = b["scaler"].transform(row)
            cluster = int(b["km"].predict(xs)[0])
            d = float(np.linalg.norm(xs[0] - b["km"].cluster_centers_[cluster]))
            group = b["names"][cluster]
            st.success(f"Group: **{group}**")
            st.info(PRODUCT_IDEAS.get(group, ""))
            if d > b["threshold"]:
                st.warning("Unusual, review manually. (Far from its group; "
                           "this does NOT mean suspicious or fraud.)")
            else:
                st.success("Looks usual.")
            st.caption(f"Distance to group centre: {d:.2f} (flag threshold "
                       f"{b['threshold']:.2f}). Model silhouette score: {b['sil']:.2f}. "
                       "Simulated data, for teaching only.")

    # --------------------------- model tab ------------------------------
    with tab_model:
        data = b["data"]
        st.subheader("1. The data (first rows)")
        st.dataframe(data[FEATURES + ["hidden_group"]].head())
        st.caption(f"{len(data)} accounts: 3 hidden groups plus {b['n_planted']} planted odd accounts.")

        st.subheader("2. Elbow curve and silhouette score")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(b["ks"], b["inertias"], "o-"); ax[0].set_title("Elbow curve (inertia)")
        ax[0].set_xlabel("k")
        ax[1].plot(b["ks"], b["sils"], "o-", color="green"); ax[1].set_title("Silhouette score")
        ax[1].set_xlabel("k")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        best_k = b["ks"][int(np.argmax(b["sils"]))]
        st.caption(f"Best silhouette is at k = {best_k}; we use k = {K_CHOSEN} "
                   "(the number of hidden groups).")

        st.subheader("3. Group averages (original units)")
        st.dataframe(b["centers"])

        st.subheader("4. PCA view, with unusual accounts marked")
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for c, name in sorted(b["names"].items()):
            m = (data["cluster"] == c).to_numpy()
            ax.scatter(b["pts"][m, 0], b["pts"][m, 1], s=14, label=name)
        u = data["unusual"].to_numpy()
        ax.scatter(b["pts"][u, 0], b["pts"][u, 1], s=90, facecolors="none",
                   edgecolors="red", linewidths=1.5, label="unusual")
        ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.legend(fontsize=8)
        st.pyplot(fig); plt.close(fig)
        st.caption(f"Two PCA components explain {b['pca'].explained_variance_ratio_.sum():.0%} "
                   "of the variation.")

        st.subheader("5. Metrics")
        km_inertia = b["km"].inertia_
        st.table(pd.DataFrame({
            "Value": [f"{km_inertia:.1f}", f"{b['sil']:.3f}",
                      f"{b['n_flagged']} of {len(data)}",
                      f"{b['caught']} of {b['n_planted']}"]},
            index=["Inertia (k = %d)" % K_CHOSEN, "Silhouette score",
                   "Unusual accounts flagged (top 2% distance)",
                   "Planted odd accounts caught"]))

        st.subheader("6. Found groups vs hidden groups")
        st.dataframe(pd.crosstab(data["hidden_group"], data["group"]))
        st.caption("There is no accuracy here because there is no target column. "
                   "'Unusual' only means far from the group, never suspicious or fraud.")

        st.subheader("7. Stretch: what changes with k = 2 or k = 6?")
        st.write("Silhouette scores: " + ", ".join(
            f"k={k}: {s:.2f}" for k, s in zip(b["ks"], b["sils"]) if k in (2, 3, 6)))
        st.caption("With k = 2, two different kinds of customer are merged, so one product idea "
                   "must serve both. With k = 6, groups split into very small pieces, so the "
                   "bank would need too many products.")


main()
