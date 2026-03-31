import matplotlib.pyplot as plt 
import pickle 
import ipdb 
import numpy as np 
import os 

"""
data_path = "data/performance_ensemble_noaug_reg_lambda_02_rho_01/test/repeats_data.pickle"
plot_save_path = "plots/article_plots/performance_ensemble_noaug_reg_lambda_02_rho_01"
"""

data_path = "//home/antonin-deschemps/Documents/code/review_papier/outputs/normal_thresholding/100_10000/normal/repeats_data_with_fpr.pickle"
plot_save_path = "//home/antonin-deschemps/Documents/code/review_papier/outputs/normal_thresholding/100_10000/normal"

plot_data = pickle.load(open(data_path, "rb"))
keys_to_names = {"dic": "dicentrics", "frag": "fragments"}

for class_index, class_key in enumerate(plot_data.keys()):
    
    fig, ax = plt.subplots(nrows=1, ncols=4, figsize=(24, 8))

    for stat_index, stat_key in enumerate(("precision", "recall", "fdr", "fp_img")):

        q_50_map = np.zeros_like(plot_data[class_key][:,:,0,stat_index])
        q_50_map = np.zeros((plot_data[class_key].shape[0]-1, plot_data[class_key].shape[1]))
        
        #for confidence in range(0, plot_data[class_key].shape[0]):
        for confidence in range(q_50_map.shape[0]):
            #for vote in range(0, plot_data[class_key].shape[1]):
            for vote in range(q_50_map.shape[1]):

                q_50_map[confidence, vote] = np.quantile(plot_data[class_key][confidence, vote, :, stat_index], 0.50)

        if stat_key == "precision":
            q_50_map[np.isnan(q_50_map)] = 1
        
        if stat_key == "recall":
            q_50_map[np.isnan(q_50_map)] = 0

        if stat_key == "fdr":
            q_50_map[np.isnan(q_50_map)] = 0

        if stat_key == "fp_img":
            q_50_map[np.isnan(q_50_map)] = 0
            q_50_map = np.log10(q_50_map + 1e-3)

        median = ax[stat_index].imshow(q_50_map, cmap="bwr", interpolation="nearest")

    # title and axis names 

        ax[stat_index].set_xlabel("votes", fontsize=16)
        ax[stat_index].set_ylabel("confidences", fontsize=16)
        ax[stat_index].set_title("{0} for class {1}".format(stat_key, keys_to_names[class_key]), fontsize=16)
        #ax[stat_index].set_axis_off()

        fig.colorbar(median, ax=ax[stat_index])

    plt.savefig(os.path.join(plot_save_path, "plot_{}.png".format(class_key)), bbox_inches="tight")


# plotting ensemble performance variation wrt a single vote threshold 

votes = 5
colors = ("red", "blue", "green")
class_matches = {"dic": "dicentrics", "frag": "fragments"}
metafer_performance = {"precision": 0.72, "recall": 0.30}


fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(36, 12), sharex=True, sharey=True)

fig.suptitle("Model performance (ensemble of regularized models)", fontsize=32)

for class_index, class_key in enumerate(plot_data.keys()):

    for stat_index, stat_key in enumerate(("precision", "recall")):

        data = plot_data[class_key][:, votes,:, stat_index]
        q_50_stat = np.quantile(data, 0.5, 1)
        q_5_stat = np.quantile(data, 0.025, 1)
        q_95_stat = np.quantile(data, 0.975, 1)

        ax[class_index].fill_between(np.linspace(0,1,11), q_5_stat, q_95_stat, color=colors[stat_index], alpha=0.2)
        ax[class_index].plot(np.linspace(0,1,11), q_50_stat, color=colors[stat_index], label=stat_key)
        ax[class_index].grid(visible=True)
        ax[class_index].set_xlim([0, 1])
        ax[class_index].set_ylim([0, 1])
        ax[class_index].set_facecolor('whitesmoke')
        ax[class_index].set_title("performance on {}".format(class_matches[class_key]), fontsize=32)

        if class_key == "dic":

            ax[class_index].hlines(y=metafer_performance[stat_key], color=colors[stat_index], xmin=0, xmax=1, linestyles="dashed")

    ax[class_index].set_xlabel("confidence", fontsize=32)
    ax[class_index].set_ylabel("precision, recall", fontsize=32)

plt.savefig(os.path.join(plot_save_path, f"ensemble_perf_{votes}_votes.png"), bbox_inches="tight")
plt.close()

for class_index, class_key in enumerate(plot_data.keys()):

    for stat_index, stat_key in enumerate(("precision", "recall")):

        data = plot_data[class_key][4, votes,:, stat_index]
        q_50_stat = np.quantile(data, 0.5)
        q_5_stat = np.quantile(data, 0.025)
        q_95_stat = np.quantile(data, 0.975)
        print(f"{stat_key} {class_key} q25 {q_5_stat} q975 {q_95_stat} mean {data.mean()}")
