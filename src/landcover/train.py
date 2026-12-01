from landcover.data import load_image, load_labels, get_band, flatten_image, flatten_labels, unflatten_predictions
from landcover.features import add_indices
from landcover.evaluate import macro_iou, per_class_iou, class_balance, evaluate_region, evaluation_split, evaluate_kfold, normalized_confusion
from landcover.models import make_knn, make_rf, make_knn_pca, make_rf_smote
from landcover.visualization import plot_map,add_legend,plot_confusion, plot_class_balance, rgb_image
from sklearn.base import clone
import matplotlib.pyplot as plt 
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")



s2_arn = load_image("data/raw/s2_arn.tif")
s2_ren = load_image("data/raw/s2_ren.tif")
s2_wur = load_image("data/raw/s2_wur.tif")
print("The size of the image before the indices is: ", s2_arn.shape)

# add the extra indices to the images 
s2_arn = add_indices(s2_arn)
s2_ren = add_indices(s2_ren)
s2_wur = add_indices(s2_wur)
print("The size of the image after adding the indices is: ", s2_arn.shape)

# flatten the images into a 2D 
X_train = flatten_image(s2_arn)
X_val = flatten_image(s2_ren)
X_wur = flatten_image(s2_wur)
print("The size of the training set with the features is: ",X_train.shape)

# load the labels (Arnhem and Renkum only)
lc_arn = load_labels("data/raw/lc_arn.tif")
lc_ren = load_labels("data/raw/lc_ren.tif")
print(lc_arn.shape)

# define the labels of the training  and validation set and flatten them 
y_train = flatten_labels(lc_arn)
y_val = flatten_labels(lc_ren)

print("The size of the training set with labes is : ",y_train.shape)
print(np.unique(y_train))   

print("Check the class balance")
print("The class balance of Arnhem\n")
print(class_balance(y_train))
print("The class balance of Rencum\n")
print(class_balance(y_val))
plot_class_balance({"Arnhem (train)": y_train, "Renkum (val)": y_val})
plt.show()

# chose the validation method: "evaluate_region" "evaluate_kfold" "evaluation_split"
mode = "kfold"

X_all = np.concatenate([X_train, X_val])
y_all = np.concatenate([y_train, y_val])

# train the model 
#model = make_rf()
#model_used = "RF"
model = make_knn_pca()
model_used = "KNN"
#model = make_rf_smote()
#model_used = "RF+SMOTE"


if mode == "region":
    y_true, y_pred = evaluate_region(model, X_train, y_train, X_val, y_val)

elif mode == "kfold":
    evaluate_kfold(model, X_all, y_all, n_splits=5)

elif mode == "split":
    y_true, y_pred = evaluation_split(model, X_all, y_all)

ClASS_IDS = list(range(10))
# confusion matrix (not available for kfold)
if mode != "kfold":
    cm = normalized_confusion(y_true, y_pred,ClASS_IDS)
    plot_confusion(cm, ClASS_IDS, title=f"{model_used} - {mode}")


if mode == "region":
    print("Per class IoU: ", per_class_iou(y_val, y_pred, ClASS_IDS))

    os.makedirs("outputs", exist_ok=True)

    height, width = s2_ren.shape[1:]
    pred_map = unflatten_predictions(y_pred, height=height, width=width)

    fig, axs = plt.subplots(1, 2, figsize=(12, 7))
    plot_map(lc_ren, "Renkum: true", axs[0])
    plot_map(pred_map, f"Renkum: predicted ({model_used})", axs[1])
    plt.tight_layout(rect=(0, 0.12, 1, 1))   # leave room at the bottom for the legend
    add_legend(fig)
    plt.savefig(f"outputs/renkum_map_{model_used}.png", dpi=150, bbox_inches="tight")
    plt.show()


# ---- predict Wageningen (no labels) ----
final_model = clone(model)          
final_model.fit(X_train, y_train)   # or np.concatenate([X_train, X_val]) for more data

pred_wur = final_model.predict(X_wur)
h, w = s2_wur.shape[1:]
pred_map_wur = unflatten_predictions(pred_wur, height=h, width=w)

fig, axs = plt.subplots(1, 2, figsize=(12, 7))
axs[0].imshow(rgb_image(s2_wur))
axs[0].set_title("Wageningen: Sentinel-2 RGB")
axs[0].axis("off")
plot_map(pred_map_wur, f"Wageningen: predicted ({model_used})", axs[1])
plt.tight_layout(rect=(0, 0.12, 1, 1))
add_legend(fig)
plt.savefig(f"outputs/wageningen_map_{model_used}.png", dpi=150, bbox_inches="tight")
plt.show()