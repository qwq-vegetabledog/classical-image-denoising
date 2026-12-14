import time
import csv
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.noise import add_gaussian_noise

from src.filters import (
    mean_filter,
    gaussian_filter,
    median_filter,
    bilateral_filter
)

from src.nlm import (
    non_local_means_pixelwise,
    non_local_means_patchwise
)

from src.metrics import evaluate

def benchmark(func, image,repeat = 3,**kwargs):
    times = []
    for i in range(repeat):
        start = time.perf_counter()
        out = func(image, **kwargs)
        end = time.perf_counter()
        times.append(end-start)
    return out, np.median(times)

def print_results(results):

    print(f"{'Method':<18} {'MSE':>10} {'RMSE':>10} "
          f"{'PSNR':>10} {'SSIM':>10} {'Runtime':>10}")

    for name, metrics in results.items():

        print(
            f"{name:<18} "
            f"{metrics['MSE']:>10.4f} "
            f"{metrics['RMSE']:>10.4f} "
            f"{metrics['PSNR']:>10.4f} "
            f"{metrics['SSIM']:>10.4f} "
            f"{metrics['Runtime']:>10.4f}"
        )

def save_results(results):

    with open("results/metrics.csv", "w",
              newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Method", "MSE", "RMSE",
            "PSNR", "SSIM", "Runtime"
        ])

        for name, metrics in results.items():

            writer.writerow([
                name,
                metrics["MSE"],
                metrics["RMSE"],
                metrics["PSNR"],
                metrics["SSIM"],
                metrics["Runtime"]
            ])

def plot_images(image, noisy_image, denoised_images):

    images = {
        "Original": image,
        "Noisy": noisy_image,
        **denoised_images
    }

    plt.figure(figsize=(16, 8))

    for i, (name, img) in enumerate(images.items()):

        plt.subplot(2, 4, i+1)
        plt.imshow(img)
        plt.title(name)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("results/denoising_comparison.png", dpi=300)
    plt.show()

def plot_metrics(results):

    for metric in ["MSE", "RMSE", "PSNR", "SSIM", "Runtime"]:

        names = list(results.keys())

        if metric == "Runtime":
            names.remove("Noisy")

        values = [results[name][metric] for name in names]

        plt.figure(figsize=(10, 5))
        plt.bar(names, values)

        plt.ylabel(metric)
        plt.title(metric + " Comparison")
        plt.xticks(rotation=30)

        if metric == "Runtime":
            plt.yscale("log")

        plt.tight_layout()

        plt.savefig(
            "results/" + metric + "_comparison.png",
            dpi=300
        )

        plt.show()

def plot_quality_cost(results):

    for metric in ["PSNR", "SSIM"]:

        plt.figure(figsize=(9, 6))

        for name, metrics in results.items():

            if name == "Noisy":
                continue

            runtime = metrics["Runtime"]
            quality = metrics[metric]

            plt.scatter(runtime, quality)

            plt.annotate(
                name,
                (runtime, quality),
                xytext=(5, 5),
                textcoords="offset points"
            )

        plt.xscale("log")
        plt.xlabel("Runtime (s)")
        plt.ylabel(metric)
        plt.title(metric + " vs Runtime")
        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            "results/" + metric + "_vs_runtime.png",
            dpi=300
        )

        plt.show()

def main():

    os.makedirs("results", exist_ok=True)

    image = cv2.imread("test.jpg")

    if image is None:
        raise FileNotFoundError("Cannot load test.jpg")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (64, 64))

    # Generate Gaussian noise
    np.random.seed(42)

    sigma = 25

    noisy_image = add_gaussian_noise(
        image, mean=0, sigma=sigma
    )

    # Define denoising methods
    methods = {
        "Mean": (
            mean_filter,
            {"kernel_size": 5}
        ),

        "Gaussian": (
            gaussian_filter,
            {"kernel_size": 5, "sigma": 1}
        ),

        "Median": (
            median_filter,
            {"kernel_size": 5}
        ),

        "Bilateral": (
            bilateral_filter,
            {"kernel_size": 5,
             "sigma_s": 1,
             "sigma_r": 25}
        ),

        "Pixelwise NLM": (
            non_local_means_pixelwise,
            {"patch_size": 3,
             "search_size": 11,
             "sigma": sigma,
             "h": 0.55*sigma}
        ),

        "Patchwise NLM": (
            non_local_means_patchwise,
            {"patch_size": 3,
             "search_size": 11,
             "sigma": sigma,
             "h": 0.55*sigma}
        )
    }

    # Initialize results
    results = {}
    denoised_images = {}

    results["Noisy"] = evaluate(image, noisy_image)
    results["Noisy"]["Runtime"] = 0

    # Run denoising experiments
    for name, (func, params) in methods.items():

        print(f"Running {name}...")

        out, runtime = benchmark(
            func, noisy_image, **params
        )

        denoised_images[name] = out

        results[name] = evaluate(image, out)
        results[name]["Runtime"] = runtime

    # Export and visualize results
    print_results(results)

    save_results(results)

    plot_images(image, noisy_image, denoised_images)

    plot_metrics(results)

    plot_quality_cost(results)


if __name__ == "__main__":
    main()
