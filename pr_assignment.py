import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

# Load data
df = pd.read_csv('crimes.csv')

# stats
#print(df.shape)
#print(df.columns.tolist())
#print(df.head())
#print(df['split'].value_counts())
#print(df['killer_id'].nunique(), "killers")

# ============================================================
# Q1 - Exploratory Distributions
# ============================================================





# Use TRAIN + VAL for exploration
df_explore = df[df['split'].isin(['TRAIN', 'VAL'])].copy()

# --- 1a) Histograms for hour_float, victim_age, latitude, longitude ---
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = ['hour_float', 'victim_age', 'latitude', 'longitude']

for ax, feat in zip(axes.ravel(), features):
    ax.hist(df_explore[feat], bins=50, density=True, alpha=0.7, edgecolor='black')
    ax.set_title(f'Distribution of {feat}')
    ax.set_xlabel(feat)
    ax.set_ylabel('Density')

plt.tight_layout()
plt.savefig('q1_histograms.png', dpi=150)
plt.show()

# --- 1b) Fit single Gaussian and 3-component GMM to hour_float ---
h = df_explore['hour_float'].values

# Single Gaussian MLE
mu_h = np.mean(h)
sigma_h = np.std(h)  # population std (MLE)
print(f"Single Gaussian: mu = {mu_h:.3f}, sigma = {sigma_h:.3f}")

# 3-component GMM
gmm = GaussianMixture(n_components=3, random_state=42)
gmm.fit(h.reshape(-1, 1))

print("GMM weights:", gmm.weights_)
print("GMM means:", gmm.means_.flatten())
print("GMM variances:", gmm.covariances_.flatten())

# --- 1c) Plot histogram + single Gaussian + GMM on same figure ---
x_grid = np.linspace(0, 24, 500)

# Single Gaussian density
single_pdf = norm.pdf(x_grid, mu_h, sigma_h)

# GMM density
gmm_pdf = np.zeros_like(x_grid)
for j in range(3):
    w = gmm.weights_[j]
    m = gmm.means_[j, 0]
    s = np.sqrt(gmm.covariances_[j, 0, 0])
    gmm_pdf += w * norm.pdf(x_grid, m, s)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(h, bins=50, density=True, alpha=0.5, edgecolor='black', label='Histogram')
ax.plot(x_grid, single_pdf, 'r-', lw=2, label=f'Single Gaussian (μ={mu_h:.1f}, σ={sigma_h:.1f})')
ax.plot(x_grid, gmm_pdf, 'b-', lw=2, label='3-component GMM')
ax.set_xlabel('hour_float')
ax.set_ylabel('Density')
ax.set_title('hour_float: Histogram vs Single Gaussian vs GMM')
ax.legend()
plt.tight_layout()
plt.savefig('q1_hour_float_fits.png', dpi=150)
plt.show()

# --- 1d) 2D exploratory plot: hour_float vs latitude (no labels) ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df_explore['hour_float'], df_explore['latitude'], 
           alpha=0.3, s=5, c='steelblue')
ax.set_xlabel('hour_float')
ax.set_ylabel('latitude')
ax.set_title('hour_float vs latitude (TRAIN + VAL, no labels)')
plt.tight_layout()
plt.savefig('q1_hour_vs_lat.png', dpi=150)
plt.show()

# ============================================================
# Q2 - Maximum Likelihood Gaussians per killer
# ============================================================





import seaborn as sns
from matplotlib.patches import Ellipse

# Continuous features
cont_features = ['hour_float', 'latitude', 'longitude', 'victim_age',
                 'temp_c', 'humidity', 'dist_precinct_km', 'pop_density']

df_train = df[df['split'] == 'TRAIN'].copy()
S = df_train['killer_id'].nunique()  # 8 killers
killers = sorted(df_train['killer_id'].unique())

# ---- (a) & (b) MLE from scratch + verification ----
mle_params = {}

# ---- (a) & (b) MLE from scratch + verification ----
from scipy.stats import multivariate_normal

mle_params = {}
eps = 1e-6  # small regularisation to avoid singular covariance

for k in killers:
    X_k = df_train[df_train['killer_id'] == k][cont_features].values
    Nk = X_k.shape[0]
    
    # MLE from scratch
    mu_k = np.mean(X_k, axis=0)
    diff = X_k - mu_k
    Sigma_k = (diff.T @ diff) / Nk
    
    # Regularise: add small value to diagonal
    Sigma_k_reg = Sigma_k + eps * np.eye(Sigma_k.shape[0])
    
    # Verification with numpy
    mu_verify = np.mean(X_k, axis=0)
    Sigma_verify = np.cov(X_k, rowvar=False, ddof=0)
    
    assert np.allclose(mu_k, mu_verify), f"Mean mismatch for killer {k}"
    assert np.allclose(Sigma_k, Sigma_verify), f"Cov mismatch for killer {k}"
    
    # Log-likelihood verification (using regularised covariance)
    ll_ours = np.sum(multivariate_normal.logpdf(X_k, mean=mu_k, cov=Sigma_k_reg))
    ll_lib = np.sum(multivariate_normal.logpdf(X_k, mean=mu_verify, cov=Sigma_verify + eps * np.eye(Sigma_k.shape[0])))
    assert np.abs(ll_ours - ll_lib) < 1e-6, f"Log-likelihood mismatch for killer {k}"
    
    mle_params[k] = {'mu': mu_k, 'Sigma': Sigma_k, 'Sigma_reg': Sigma_k_reg, 'Nk': Nk}
    print(f"Killer {k}: Nk={Nk}, mu={np.round(mu_k, 2)}, LL={ll_ours:.2f}")

print("\nAll MLE estimates verified successfully!")
# ---- (c) Covariance heatmaps ----
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for idx, k in enumerate(killers):
    ax = axes[idx // 4, idx % 4]
    Sigma_k = mle_params[k]['Sigma']
    
    # Correlation matrix with safe division
    D = np.sqrt(np.diag(Sigma_k))
    D[D < 1e-10] = 1.0  # avoid division by zero for near-constant features
    R_k = Sigma_k / np.outer(D, D)
    
    sns.heatmap(R_k, ax=ax, xticklabels=cont_features, yticklabels=cont_features,
                cmap='coolwarm', vmin=-1, vmax=1, center=0, annot=False,
                square=True, cbar_kws={'shrink': 0.6})
    ax.set_title(f'Killer {k} (N={mle_params[k]["Nk"]})', fontsize=10)
    ax.tick_params(labelsize=6)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

plt.suptitle('Correlation Matrices per Killer (Continuous Features)', fontsize=14)
plt.tight_layout()
plt.savefig('q2_correlation_heatmaps.png', dpi=150)
plt.show()

# ---- (c) Mahalanobis ellipses --
def plot_ellipses(feat_x, feat_y, title, filename):
    ix = cont_features.index(feat_x)
    iy = cont_features.index(feat_y)
    
    colors = plt.cm.Set1(np.linspace(0, 1, S))
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for idx, k in enumerate(killers):
        X_k = df_train[df_train['killer_id'] == k][cont_features].values
        x2d = X_k[:, [ix, iy]]  # (Nk, 2)
        
        # 2D mean and covariance
        mu2 = np.mean(x2d, axis=0)
        diff2 = x2d - mu2
        Sigma2 = (diff2.T @ diff2) / x2d.shape[0]
        
        # Mahalanobis distances
        Sigma2_inv = np.linalg.inv(Sigma2)
        mahal = np.array([d @ Sigma2_inv @ d for d in diff2])
        c_k = np.max(mahal)
        
        # Ellipse from eigendecomposition
        eigvals, eigvecs = np.linalg.eigh(Sigma2)
        angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
        width = 2 * np.sqrt(c_k * eigvals[1])
        height = 2 * np.sqrt(c_k * eigvals[0])
        
        # Plot points
        ax.scatter(x2d[:, 0], x2d[:, 1], s=8, alpha=0.4, color=colors[idx], label=f'Killer {k}')
        # Plot ellipse
        ell = Ellipse(xy=mu2, width=width, height=height, angle=angle,
                      edgecolor=colors[idx], facecolor='none', lw=2)
        ax.add_patch(ell)
    
    ax.set_xlabel(feat_x)
    ax.set_ylabel(feat_y)
    ax.set_title(title)
    ax.legend(fontsize=8, markerscale=2)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

# Two 2D projections
plot_ellipses('latitude', 'longitude',
              'Mahalanobis Ellipses: Latitude vs Longitude',
              'q2_ellipses_lat_lon.png')

plot_ellipses('hour_float', 'latitude',
              'Mahalanobis Ellipses: Hour vs Latitude',
              'q2_ellipses_hour_lat.png')





# ============================================================
# Q3 - Multiclass Gaussian Bayes Classifier
# ============================================================






from scipy.stats import multivariate_normal
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA

# ---- (a) Implement Bayes classifier ----

# Class priors from TRAIN
N_train = len(df_train)
priors = {}
for k in killers:
    priors[k] = mle_params[k]['Nk'] / N_train
    print(f"Prior for killer {k}: {priors[k]:.4f}")

def bayes_classify(X, mle_params, priors, killers):
    """
    For each row in X, compute posterior P(K=k | x) for all k
    and return posterior matrix and hard predictions.
    """
    N = X.shape[0]
    S = len(killers)
    log_posteriors = np.zeros((N, S))
    
    for j, k in enumerate(killers):
        mu_k = mle_params[k]['mu']
        Sigma_k = mle_params[k]['Sigma_reg']
        prior_k = priors[k]
        
        # Log-likelihood + log-prior
        log_lik = multivariate_normal.logpdf(X, mean=mu_k, cov=Sigma_k)
        log_posteriors[:, j] = np.log(prior_k) + log_lik
    
    # Normalise using log-sum-exp trick
    log_sum = np.max(log_posteriors, axis=1, keepdims=True) + \
              np.log(np.sum(np.exp(log_posteriors - np.max(log_posteriors, axis=1, keepdims=True)), axis=1, keepdims=True))
    log_posteriors_norm = log_posteriors - log_sum
    posteriors = np.exp(log_posteriors_norm)
    
    # Hard predictions
    pred_indices = np.argmax(posteriors, axis=1)
    predictions = np.array([killers[i] for i in pred_indices])
    
    return posteriors, predictions

# ---- (b) Evaluate on TRAIN and VAL ----

# TRAIN evaluation
X_train = df_train[cont_features].values
y_train = df_train['killer_id'].values
posteriors_train, preds_train = bayes_classify(X_train, mle_params, priors, killers)

acc_train = accuracy_score(y_train, preds_train)
print(f"\nBayes Classifier - TRAIN accuracy: {acc_train:.4f}")

# VAL evaluation
df_val = df[df['split'] == 'VAL'].copy()
X_val = df_val[cont_features].values
y_val = df_val['killer_id'].values
posteriors_val, preds_val = bayes_classify(X_val, mle_params, priors, killers)

acc_val = accuracy_score(y_val, preds_val)
print(f"Bayes Classifier - VAL accuracy:   {acc_val:.4f}")

# Confusion matrix on VAL
cm_val = confusion_matrix(y_val, preds_val, labels=killers)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val, display_labels=killers)
disp.plot(ax=ax, cmap='Blues')
ax.set_title(f'Gaussian Bayes - VAL Confusion Matrix (Acc={acc_val:.4f})')
plt.tight_layout()
plt.savefig('q3_confusion_matrix_val.png', dpi=150)
plt.show()

# ---- (c) Decision regions in 2D PCA space ----

# Fit PCA on TRAIN continuous features
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

pca = PCA(n_components=2)
Z_train = pca.fit_transform(X_train_scaled)
Z_val = pca.transform(X_val_scaled)

print(f"\nPCA explained variance: {pca.explained_variance_ratio_}")
print(f"Total explained: {sum(pca.explained_variance_ratio_):.4f}")

# Create a mesh grid in PCA space
x_min, x_max = Z_train[:, 0].min() - 1, Z_train[:, 0].max() + 1
y_min, y_max = Z_train[:, 1].min() - 1, Z_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                      np.linspace(y_min, y_max, 300))
grid_pca = np.c_[xx.ravel(), yy.ravel()]

# Inverse transform grid points back to original feature space
grid_scaled = pca.inverse_transform(grid_pca)
grid_original = scaler.inverse_transform(grid_scaled)

# Classify each grid point
_, grid_preds = bayes_classify(grid_original, mle_params, priors, killers)

# Plot decision regions
fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.Set1(np.linspace(0, 1, len(killers)))
cmap_bg = plt.cm.Set1

# Background decision regions
grid_pred_num = np.array([killers.index(p) for p in grid_preds]).reshape(xx.shape)
ax.contourf(xx, yy, grid_pred_num, alpha=0.2, levels=np.arange(-0.5, len(killers), 1),
            cmap=cmap_bg)
ax.contour(xx, yy, grid_pred_num, levels=np.arange(-0.5, len(killers), 1),
           colors='k', linewidths=0.5)

# Plot TRAIN points colored by TRUE killer
for i, k in enumerate(killers):
    mask = y_train == k
    ax.scatter(Z_train[mask, 0], Z_train[mask, 1], s=10, alpha=0.5,
               color=colors[i], label=f'Killer {k}', edgecolors='none')

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title(f'Bayes Classifier Decision Regions in PCA Space (VAL Acc={acc_val:.4f})')
ax.legend(fontsize=8, markerscale=2)
plt.tight_layout()
plt.savefig('q3_decision_regions_pca.png', dpi=150)
plt.show()



# ============================================================
# Q4 - Linear Classifier
# ============================================================








from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ---- Prepare full feature vectors (continuous + one-hot categorical) ----
cat_features = ['weapon_code', 'scene_type', 'weather', 'vic_gender']

# One-hot encode categorical features
ohe = OneHotEncoder(sparse_output=False, dtype=np.float64)
ohe.fit(df[cat_features])

def prepare_features(df_subset):
    """Combine standardised continuous + one-hot categorical features."""
    X_cont = df_subset[cont_features].values
    X_cat = ohe.transform(df_subset[cat_features].values)
    return np.hstack([X_cont, X_cat])

# Build feature matrices (raw, before scaling)
X_train_raw = prepare_features(df_train)
X_val_raw = prepare_features(df_val)

# Standardise continuous features only (one-hot stays as-is)
scaler_full = StandardScaler()
dc = len(cont_features)

# Fit scaler on TRAIN continuous part only
scaler_full.fit(X_train_raw[:, :dc])

def scale_features(X):
    X_scaled = X.copy()
    X_scaled[:, :dc] = scaler_full.transform(X[:, :dc])
    return X_scaled

X_train_full = scale_features(X_train_raw)
X_val_full = scale_features(X_val_raw)

y_train = df_train['killer_id'].values
y_val = df_val['killer_id'].values

d_total = X_train_full.shape[1]
print(f"Total feature dimension d = {d_total} (dc={dc} continuous + {d_total-dc} one-hot)")
print(f"One-hot categories: {ohe.get_feature_names_out().tolist()}")

# ---- (a) Train linear classifier with SSE loss ----
# f(x) = Wx + b, trained with sum-of-squared-errors against one-hot targets
# This is equivalent to multiclass linear regression

# Create one-hot target matrix (N x S)
def make_onehot_targets(y, killers):
    T = np.zeros((len(y), len(killers)))
    for i, yi in enumerate(y):
        T[i, killers.index(yi)] = 1.0
    return T

T_train = make_onehot_targets(y_train, killers)

# Add bias by appending column of 1s to X
X_train_bias = np.hstack([X_train_full, np.ones((X_train_full.shape[0], 1))])
X_val_bias = np.hstack([X_val_full, np.ones((X_val_full.shape[0], 1))])

# SSE solution with L2 regularisation: W = (X^T X + lambda*I)^{-1} X^T T
# Try different lambda values
best_acc = 0
best_lam = 0
best_W = None

for lam in [0, 0.001, 0.01, 0.1, 1.0, 10.0]:
    A = X_train_bias.T @ X_train_bias + lam * np.eye(X_train_bias.shape[1])
    W = np.linalg.solve(A, X_train_bias.T @ T_train)  # (d+1, S)
    
    # Predict on VAL
    scores_val = X_val_bias @ W  # (N_val, S)
    preds_val = np.array([killers[j] for j in np.argmax(scores_val, axis=1)])
    acc = accuracy_score(y_val, preds_val)
    print(f"  lambda={lam:>6.3f} -> VAL accuracy: {acc:.4f}")
    
    if acc > best_acc:
        best_acc = acc
        best_lam = lam
        best_W = W

print(f"\nBest lambda: {best_lam}, Best VAL accuracy: {best_acc:.4f}")

# ---- (b) Final evaluation with best lambda ----
# TRAIN accuracy
scores_train = X_train_bias @ best_W
preds_train_q4 = np.array([killers[j] for j in np.argmax(scores_train, axis=1)])
acc_train_q4 = accuracy_score(y_train, preds_train_q4)
print(f"Linear Classifier - TRAIN accuracy: {acc_train_q4:.4f}")
print(f"Linear Classifier - VAL accuracy:   {best_acc:.4f}")

# VAL predictions
scores_val = X_val_bias @ best_W
preds_val_q4 = np.array([killers[j] for j in np.argmax(scores_val, axis=1)])

# Confusion matrix
cm_val_q4 = confusion_matrix(y_val, preds_val_q4, labels=killers)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val_q4, display_labels=killers)
disp.plot(ax=ax, cmap='Blues')
ax.set_title(f'Linear Classifier - VAL Confusion Matrix (Acc={best_acc:.4f})')
plt.tight_layout()
plt.savefig('q4_confusion_matrix_val.png', dpi=150)
plt.show()

# ---- (c) Decision regions in PCA space ----
# Reuse PCA from Q3 (fitted on TRAIN continuous features)
# For grid points, we need to go: PCA space -> original continuous -> add dummy categorical -> predict

# We'll project the weight matrix into PCA space for approximate boundaries
# But for proper decision regions, we do the full inverse transform approach

x_min, x_max = Z_train[:, 0].min() - 1, Z_train[:, 0].max() + 1
y_min, y_max = Z_train[:, 1].min() - 1, Z_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                      np.linspace(y_min, y_max, 300))
grid_pca = np.c_[xx.ravel(), yy.ravel()]

# Inverse PCA -> scaled continuous features -> original scale
grid_cont_scaled = pca.inverse_transform(grid_pca)
grid_cont_original = scaler.inverse_transform(grid_cont_scaled)

# For categorical features, use the mode (most common) from TRAIN
cat_mode = df_train[cat_features].mode().iloc[0].values
cat_mode_ohe = ohe.transform(cat_mode.reshape(1, -1))
cat_mode_repeated = np.repeat(cat_mode_ohe, grid_pca.shape[0], axis=0)

# Scale continuous part with the full scaler
grid_cont_fullscaled = scaler_full.transform(grid_cont_original)

# Combine and add bias
grid_full = np.hstack([grid_cont_fullscaled, cat_mode_repeated])
grid_bias = np.hstack([grid_full, np.ones((grid_full.shape[0], 1))])

# Predict
grid_scores = grid_bias @ best_W
grid_preds_q4 = np.argmax(grid_scores, axis=1).reshape(xx.shape)

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
ax.contourf(xx, yy, grid_preds_q4, alpha=0.2, levels=np.arange(-0.5, len(killers), 1),
            cmap=plt.cm.Set1)
ax.contour(xx, yy, grid_preds_q4, levels=np.arange(-0.5, len(killers), 1),
           colors='k', linewidths=0.5)

colors = plt.cm.Set1(np.linspace(0, 1, len(killers)))
for i, k in enumerate(killers):
    mask = y_train == k
    ax.scatter(Z_train[mask, 0], Z_train[mask, 1], s=10, alpha=0.5,
               color=colors[i], label=f'Killer {k}', edgecolors='none')

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title(f'Linear Classifier Decision Regions in PCA Space (VAL Acc={best_acc:.4f})')
ax.legend(fontsize=8, markerscale=2)
plt.tight_layout()
plt.savefig('q4_decision_regions_pca.png', dpi=150)
plt.show()





# ============================================================
# Q5 - Support Vector Machines
# ============================================================







from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier

# ---- (a) Train SVM with hyperparameter tuning ----

# We'll use the same full feature set from Q4
# X_train_full, X_val_full, y_train, y_val are already prepared

# Grid search over C and kernel parameters using VAL
results_svm = []

for kernel in ['rbf']:
    for C in [0.1, 1, 10, 100]:
        for gamma in ['scale', 0.01, 0.1, 1]:
            svm = OneVsRestClassifier(
                SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42),
                n_jobs=-1
            )
            svm.fit(X_train_full, y_train)
            
            acc_train = svm.score(X_train_full, y_train)
            acc_val = svm.score(X_val_full, y_val)
            
            results_svm.append({
                'kernel': kernel, 'C': C, 'gamma': gamma,
                'train_acc': acc_train, 'val_acc': acc_val
            })
            print(f"  kernel={kernel}, C={C:>5}, gamma={str(gamma):>6} -> "
                  f"TRAIN: {acc_train:.4f}, VAL: {acc_val:.4f}")

# Find best
results_df = pd.DataFrame(results_svm)
best_row = results_df.loc[results_df['val_acc'].idxmax()]
print(f"\nBest SVM: kernel={best_row['kernel']}, C={best_row['C']}, "
      f"gamma={best_row['gamma']}")
print(f"  TRAIN accuracy: {best_row['train_acc']:.4f}")
print(f"  VAL accuracy:   {best_row['val_acc']:.4f}")

# ---- Retrain best model ----
best_svm = OneVsRestClassifier(
    SVC(kernel=best_row['kernel'], C=best_row['C'], gamma=best_row['gamma'],
        probability=True, random_state=42),
    n_jobs=-1
)
best_svm.fit(X_train_full, y_train)

# ---- (b) Evaluation ----
preds_val_q5 = best_svm.predict(X_val_full)
acc_val_q5 = accuracy_score(y_val, preds_val_q5)

preds_train_q5 = best_svm.predict(X_train_full)
acc_train_q5 = accuracy_score(y_train, preds_train_q5)

print(f"\nSVM - TRAIN accuracy: {acc_train_q5:.4f}")
print(f"SVM - VAL accuracy:   {acc_val_q5:.4f}")

# Confusion matrix
cm_val_q5 = confusion_matrix(y_val, preds_val_q5, labels=killers)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val_q5, display_labels=killers)
disp.plot(ax=ax, cmap='Blues')
ax.set_title(f'SVM (RBF) - VAL Confusion Matrix (Acc={acc_val_q5:.4f})')
plt.tight_layout()
plt.savefig('q5_confusion_matrix_val.png', dpi=150)
plt.show()

# ---- (c) Decision regions + support vectors in PCA space ----

# Get support vectors from all OVR classifiers
support_vectors_all = []
for estimator in best_svm.estimators_:
    sv_indices = estimator.support_
    sv_points = X_train_full[sv_indices]
    support_vectors_all.append(sv_points)

# Stack all support vectors and project to PCA space
sv_all = np.vstack(support_vectors_all)
sv_unique = np.unique(sv_all, axis=0)

# Project support vectors to PCA space (scale continuous part with Q3's scaler)
sv_cont_scaled = scaler.transform(scaler_full.inverse_transform(sv_unique[:, :dc]))
Z_sv = pca.transform(sv_cont_scaled)

print(f"\nTotal unique support vectors: {sv_unique.shape[0]} out of {X_train_full.shape[0]} training points")

# Decision regions using same grid approach as Q4
# Use the full pipeline: PCA -> inverse -> add categorical -> predict
grid_preds_q5 = best_svm.predict(grid_full)
grid_preds_q5_num = np.array([killers.index(p) for p in grid_preds_q5]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(10, 8))
ax.contourf(xx, yy, grid_preds_q5_num, alpha=0.2,
            levels=np.arange(-0.5, len(killers), 1), cmap=plt.cm.Set1)
ax.contour(xx, yy, grid_preds_q5_num, levels=np.arange(-0.5, len(killers), 1),
           colors='k', linewidths=0.5)

# Plot TRAIN points
colors = plt.cm.Set1(np.linspace(0, 1, len(killers)))
for i, k in enumerate(killers):
    mask = y_train == k
    ax.scatter(Z_train[mask, 0], Z_train[mask, 1], s=10, alpha=0.4,
               color=colors[i], label=f'Killer {k}', edgecolors='none')

# Plot support vectors
ax.scatter(Z_sv[:, 0], Z_sv[:, 1], s=30, facecolors='none', edgecolors='black',
           linewidths=0.5, alpha=0.5, label=f'Support vectors (n={sv_unique.shape[0]})')

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title(f'SVM Decision Regions in PCA Space (VAL Acc={acc_val_q5:.4f})')
ax.legend(fontsize=8, markerscale=2)
plt.tight_layout()
plt.savefig('q5_decision_regions_pca.png', dpi=150)
plt.show()




# ============================================================
# Q6 - Multi-Layer Perceptron
# ============================================================





import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ---- Prepare PyTorch data ----
# Encode labels to 0-indexed
label_to_idx = {k: i for i, k in enumerate(killers)}
idx_to_label = {i: k for k, i in label_to_idx.items()}

y_train_idx = np.array([label_to_idx[y] for y in y_train])
y_val_idx = np.array([label_to_idx[y] for y in y_val])

X_train_t = torch.FloatTensor(X_train_full)
y_train_t = torch.LongTensor(y_train_idx)
X_val_t = torch.FloatTensor(X_val_full)
y_val_t = torch.LongTensor(y_val_idx)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# ---- (a) Define and train MLP ----
class MLP(nn.Module):
    def __init__(self, input_dim, hidden1, hidden2, num_classes, dropout=0.3):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

# Try a few architectures
architectures = [
    {'hidden1': 64, 'hidden2': 32, 'dropout': 0.2, 'lr': 0.001},
    {'hidden1': 128, 'hidden2': 64, 'dropout': 0.3, 'lr': 0.001},
    {'hidden1': 256, 'hidden2': 128, 'dropout': 0.3, 'lr': 0.0005},
]

best_val_acc_mlp = 0
best_model = None
best_config = None

for config in architectures:
    print(f"\nTraining: h1={config['hidden1']}, h2={config['hidden2']}, "
          f"dropout={config['dropout']}, lr={config['lr']}")
    
    model = MLP(d_total, config['hidden1'], config['hidden2'], len(killers), config['dropout'])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=1e-4)
    
    # Early stopping
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0
    best_state = None
    
    for epoch in range(300):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()
            val_preds = torch.argmax(val_outputs, dim=1).numpy()
            val_acc = accuracy_score(y_val_idx, val_preds)
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if epoch % 50 == 0:
            print(f"  Epoch {epoch:3d}: train_loss={train_loss/len(train_loader):.4f}, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
        
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break
    
    # Load best state and evaluate
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_preds = torch.argmax(model(X_val_t), dim=1).numpy()
        val_acc = accuracy_score(y_val_idx, val_preds)
        train_preds = torch.argmax(model(X_train_t), dim=1).numpy()
        train_acc = accuracy_score(y_train_idx, train_preds)
    
    print(f"  Final: TRAIN={train_acc:.4f}, VAL={val_acc:.4f}")
    
    if val_acc > best_val_acc_mlp:
        best_val_acc_mlp = val_acc
        best_model = model
        best_config = config

print(f"\nBest MLP config: {best_config}")
print(f"Best MLP VAL accuracy: {best_val_acc_mlp:.4f}")

# ---- (b) Final evaluation ----
best_model.eval()
with torch.no_grad():
    val_outputs = best_model(X_val_t)
    val_probs = torch.softmax(val_outputs, dim=1).numpy()
    preds_val_q6 = np.array([idx_to_label[i] for i in torch.argmax(val_outputs, dim=1).numpy()])
    
    train_outputs = best_model(X_train_t)
    preds_train_q6 = np.array([idx_to_label[i] for i in torch.argmax(train_outputs, dim=1).numpy()])

acc_train_q6 = accuracy_score(y_train, preds_train_q6)
acc_val_q6 = accuracy_score(y_val, preds_val_q6)
print(f"\nMLP - TRAIN accuracy: {acc_train_q6:.4f}")
print(f"MLP - VAL accuracy:   {acc_val_q6:.4f}")

# Confusion matrix
cm_val_q6 = confusion_matrix(y_val, preds_val_q6, labels=killers)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val_q6, display_labels=killers)
disp.plot(ax=ax, cmap='Blues')
ax.set_title(f'MLP - VAL Confusion Matrix (Acc={acc_val_q6:.4f})')
plt.tight_layout()
plt.savefig('q6_confusion_matrix_val.png', dpi=150)
plt.show()

# ---- (c) Permutation feature importance ----
# Get all feature names
ohe_feature_names = ohe.get_feature_names_out().tolist()
all_feature_names = cont_features + ohe_feature_names

print(f"\nComputing permutation importance for {len(all_feature_names)} features...")

# Baseline accuracy
best_model.eval()
with torch.no_grad():
    baseline_preds = torch.argmax(best_model(X_val_t), dim=1).numpy()
    A_base = accuracy_score(y_val_idx, baseline_preds)

print(f"Baseline VAL accuracy: {A_base:.4f}")

# Permutation importance (5 repeats per feature)
n_repeats = 5
importance_scores = {}

for j, feat_name in enumerate(all_feature_names):
    drops = []
    for r in range(n_repeats):
        X_val_perm = X_val_full.copy()
        np.random.seed(r * 100 + j)
        X_val_perm[:, j] = np.random.permutation(X_val_perm[:, j])
        
        X_val_perm_t = torch.FloatTensor(X_val_perm)
        with torch.no_grad():
            perm_preds = torch.argmax(best_model(X_val_perm_t), dim=1).numpy()
            A_j = accuracy_score(y_val_idx, perm_preds)
        
        drops.append(A_base - A_j)
    
    importance_scores[feat_name] = np.mean(drops)

# Sort and display
importance_df = pd.DataFrame([
    {'feature': k, 'importance': v,
     'type': 'continuous' if k in cont_features else 'categorical'}
    for k, v in importance_scores.items()
]).sort_values('importance', ascending=False)

print("\nTop 10 most important features:")
print(importance_df.head(10).to_string(index=False))

# Plot top 5
top5 = importance_df.head(5)
fig, ax = plt.subplots(figsize=(10, 5))
bar_colors = ['steelblue' if t == 'continuous' else 'coral' for t in top5['type']]
bars = ax.bar(range(len(top5)), top5['importance'].values, color=bar_colors, edgecolor='black')
ax.set_xticks(range(len(top5)))
ax.set_xticklabels(top5['feature'].values, rotation=30, ha='right')
ax.set_ylabel('Accuracy drop (ΔA)')
ax.set_title('Top 5 Most Important Features (MLP Permutation Importance)')

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='steelblue', edgecolor='black', label='Continuous'),
                   Patch(facecolor='coral', edgecolor='black', label='Categorical')]
ax.legend(handles=legend_elements, fontsize=10)

plt.tight_layout()
plt.savefig('q6_feature_importance.png', dpi=150)
plt.show()

# ============================================================
# Q7 - Principal Component Analysis
# ============================================================






# ---- (a) PCA on full standardised features ----
# X_train_full and X_val_full already have standardised continuous + one-hot categorical
# from Q4 preparation

pca_full = PCA()  # keep all components
pca_full.fit(X_train_full)

eigenvalues = pca_full.explained_variance_
explained_ratio = pca_full.explained_variance_ratio_
cumulative_ratio = np.cumsum(explained_ratio)

print("Eigenvalues (first 15):", np.round(eigenvalues[:15], 4))
print("\nExplained variance ratio (first 15):", np.round(explained_ratio[:15], 4))
print("\nCumulative explained variance:")
for i in range(len(cumulative_ratio)):
    print(f"  m={i+1:2d}: {cumulative_ratio[i]:.4f}")
    if cumulative_ratio[i] > 0.99:
        break

# ---- (b) Scree plot (eigenvalues) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left: eigenvalues
ax1.plot(range(1, len(eigenvalues) + 1), eigenvalues, 'bo-', markersize=5)
ax1.set_xlabel('Component index j')
ax1.set_ylabel('Eigenvalue $\\lambda_j$')
ax1.set_title('Scree Plot: Eigenvalues')
ax1.axvline(x=7, color='r', linestyle='--', alpha=0.7, label='m = 7')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Right: cumulative explained variance
ax2.plot(range(1, len(cumulative_ratio) + 1), cumulative_ratio, 'go-', markersize=5)
ax2.set_xlabel('Number of components m')
ax2.set_ylabel('Cumulative explained variance')
ax2.set_title('Cumulative Explained Variance')
ax2.axhline(y=0.90, color='r', linestyle='--', alpha=0.7, label='90% threshold')
ax2.axhline(y=0.95, color='orange', linestyle='--', alpha=0.7, label='95% threshold')
ax2.axvline(x=7, color='r', linestyle='--', alpha=0.3)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('q7_scree_plot.png', dpi=150)
plt.show()

# ---- Choose m based on elbow / cumulative variance ----
# Find m for 90% and 95%
m_90 = np.argmax(cumulative_ratio >= 0.90) + 1
m_95 = np.argmax(cumulative_ratio >= 0.95) + 1
print(f"\nComponents for 90% variance: m = {m_90}")
print(f"Components for 95% variance: m = {m_95}")

# We'll choose m (you can play after seeing the plot)
m_chosen = 7  # adjust after seeing elbow
print(f"Chosen m = {m_chosen}, cumulative variance = {cumulative_ratio[m_chosen-1]:.4f}")

# ---- (c) Project VAL onto PC1-PC2, colour by SVM predictions ----
pca_2d = PCA(n_components=2)
pca_2d.fit(X_train_full)

Z_train_full = pca_2d.transform(X_train_full)
Z_val_full = pca_2d.transform(X_val_full)

# Colour by SVM predictions from Q5
fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.Set1(np.linspace(0, 1, len(killers)))

for i, k in enumerate(killers):
    mask = preds_val_q5 == k
    ax.scatter(Z_val_full[mask, 0], Z_val_full[mask, 1], s=15, alpha=0.5,
               color=colors[i], label=f'Killer {k}', edgecolors='none')

ax.set_xlabel(f'PC1 ({explained_ratio[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({explained_ratio[1]*100:.1f}% variance)')
ax.set_title('VAL projected onto PC1-PC2 (coloured by SVM predictions)')
ax.legend(fontsize=8, markerscale=2)
plt.tight_layout()
plt.savefig('q7_val_pca_svm_predictions.png', dpi=150)
plt.show()

# ============================================================
# Q8 - k-means Clustering in Latent Space
# ============================================================






from sklearn.cluster import KMeans

# ---- (a) Project all splits onto first m principal components ----
m_chosen = 8

pca_m = PCA(n_components=m_chosen)
pca_m.fit(X_train_full)

Z_train_m = pca_m.transform(X_train_full)
Z_val_m = pca_m.transform(X_val_full)

# Prepare TEST features
df_test = df[df['split'] == 'TEST'].copy()
X_test_raw = prepare_features(df_test)
X_test_full = scale_features(X_test_raw)
Z_test_m = pca_m.transform(X_test_full)

print(f"PCA with m={m_chosen} components:")
print(f"  Z_train shape: {Z_train_m.shape}")
print(f"  Z_val shape:   {Z_val_m.shape}")
print(f"  Z_test shape:  {Z_test_m.shape}")

# ---- (b) Run k-means with k = S on TRAIN ----
S = len(killers)
kmeans = KMeans(n_clusters=S, random_state=42, n_init=20, max_iter=500)
kmeans.fit(Z_train_m)

clusters_train = kmeans.labels_  # cluster indices 0..S-1
clusters_val = kmeans.predict(Z_val_m)
clusters_test = kmeans.predict(Z_test_m)

print(f"\nk-means cluster sizes on TRAIN:")
for q in range(S):
    count = np.sum(clusters_train == q)
    print(f"  Cluster {q}: {count} incidents")

# ---- (c) Majority vote mapping: cluster -> killer ----
cluster_to_killer = {}

for q in range(S):
    mask = clusters_train == q
    if np.sum(mask) == 0:
        cluster_to_killer[q] = killers[0]  # fallback
        continue
    
    true_labels = y_train[mask]
    # Count occurrences of each killer in this cluster
    counts = {}
    for k in killers:
        counts[k] = np.sum(true_labels == k)
    
    best_killer = max(counts, key=counts.get)
    cluster_to_killer[q] = best_killer
    
    print(f"\nCluster {q} -> Killer {best_killer}")
    for k in killers:
        if counts[k] > 0:
            print(f"    Killer {k}: {counts[k]} incidents")

print(f"\nMapping: {cluster_to_killer}")

# Check if all killers are mapped
mapped_killers = set(cluster_to_killer.values())
print(f"Killers covered by mapping: {sorted(mapped_killers)}")
if len(mapped_killers) < S:
    print(f"WARNING: Only {len(mapped_killers)}/{S} killers are represented!")

# ---- (d) Evaluate on TRAIN and VAL ----
# TRAIN accuracy
preds_train_q8 = np.array([cluster_to_killer[c] for c in clusters_train])
acc_train_q8 = accuracy_score(y_train, preds_train_q8)
print(f"\nk-means - TRAIN accuracy: {acc_train_q8:.4f}")

# VAL accuracy
preds_val_q8 = np.array([cluster_to_killer[c] for c in clusters_val])
y_val_true = df_val['killer_id'].values
acc_val_q8 = accuracy_score(y_val_true, preds_val_q8)
print(f"k-means - VAL accuracy:   {acc_val_q8:.4f}")

# Confusion matrix on VAL
cm_val_q8 = confusion_matrix(y_val_true, preds_val_q8, labels=killers)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val_q8, display_labels=killers)
disp.plot(ax=ax, cmap='Blues')
ax.set_title(f'k-means (m={m_chosen}) - VAL Confusion Matrix (Acc={acc_val_q8:.4f})')
plt.tight_layout()
plt.savefig('q8_confusion_matrix_val.png', dpi=150)
plt.show()

# ---- (e) Apply to TEST and generate submission.csv ----
preds_test_q8 = np.array([cluster_to_killer[c] for c in clusters_test])

# For the submission, use the BEST model (SVM) for posteriors and predictions
# but also include k-means predictions for comparison

# SVM predictions and posteriors for submission
preds_test_svm = best_svm.predict(X_test_full)

# Get SVM posterior probabilities
proba_test_svm = best_svm.predict_proba(X_test_full)
# OVR predict_proba returns probabilities for each class
# Need to map columns to killers
svm_classes = best_svm.classes_

# Build submission dataframe
submission = pd.DataFrame()
submission['incident_id'] = df_test['incident_id'].values
submission['predicted_killer'] = preds_test_svm

for j, k in enumerate(killers):
    col_idx = np.where(svm_classes == k)[0][0]
    submission[f'p_killer_{k}'] = proba_test_svm[:, col_idx]

# Verify probabilities sum to ~1
prob_cols = [f'p_killer_{k}' for k in killers]
row_sums = submission[prob_cols].sum(axis=1)
print(f"\nPosterior row sums: min={row_sums.min():.6f}, max={row_sums.max():.6f}")

submission.to_csv('submission.csv', index=False)
print(f"Submission saved: {submission.shape[0]} rows")
print(f"Columns: {submission.columns.tolist()}")
print(submission.head())

# ---- (f) Scatter plot of TEST in PC1-PC2, coloured by k-means predictions ----
Z_test_2d = pca_2d.transform(X_test_full)  # reuse the 2-component PCA from Q7

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
colors = plt.cm.Set1(np.linspace(0, 1, len(killers)))

# Left: k-means predictions
ax = axes[0]
for i, k in enumerate(killers):
    mask = preds_test_q8 == k
    ax.scatter(Z_test_2d[mask, 0], Z_test_2d[mask, 1], s=15, alpha=0.5,
               color=colors[i], label=f'Killer {k}', edgecolors='none')
ax.set_xlabel(f'PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}% variance)')
ax.set_title(f'TEST: k-means predictions (Acc on VAL={acc_val_q8:.4f})')
ax.legend(fontsize=8, markerscale=2)

# Right: SVM predictions (for comparison)
ax = axes[1]
for i, k in enumerate(killers):
    mask = preds_test_svm == k
    ax.scatter(Z_test_2d[mask, 0], Z_test_2d[mask, 1], s=15, alpha=0.5,
               color=colors[i], label=f'Killer {k}', edgecolors='none')
ax.set_xlabel(f'PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}% variance)')
ax.set_ylabel(f'PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}% variance)')
ax.set_title(f'TEST: SVM predictions (Best supervised model)')
ax.legend(fontsize=8, markerscale=2)

plt.tight_layout()
plt.savefig('q8_test_scatter_comparison.png', dpi=150)
plt.show()

# ---- Final summary ----
print("\n" + "="*60)
print("FINAL MODEL COMPARISON")
print("="*60)
print(f"  Q3 - Gaussian Bayes:    VAL = 0.9050")
print(f"  Q4 - Linear Classifier: VAL = 0.8674")
print(f"  Q5 - SVM (RBF):        VAL = 0.9489")
print(f"  Q6 - MLP:              VAL = 0.9447")
print(f"  Q8 - k-means:          VAL = {acc_val_q8:.4f}")
print("="*60)
print(f"  Submission uses: SVM (best supervised model)")