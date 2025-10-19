import matplotlib.pyplot as plt

def plot(scores, mean_scores, filename='plot.png'):
    plt.figure(figsize=(10, 5))
    plt.title('Training Progress')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Mean Score')
    plt.ylim(ymin=0)
    plt.legend()
    plt.savefig(filename)
    plt.close()
    print(f"Plot saved to {filename}")