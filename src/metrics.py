import numpy as np
import cv2

def mse(image1, image2):
    image1 = image1.astype(float)
    image2 = image2.astype(float)
    return np.mean((image1-image2)**2)

def rmse(image1,image2):
    return np.sqrt(mse(image1,image2))

def psnr(image1,image2):
    error = rmse(image1,image2)
    if error==0:
        return float('inf')
    return 20*np.log10(255/error)

def ssim(image1, image2, kernel_size=11, sigma=1.5):

    x = image1.astype(float)
    y = image2.astype(float)

    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    k = (kernel_size, kernel_size)

    mu_x = cv2.GaussianBlur(x,k,sigma)
    mu_y = cv2.GaussianBlur(y,k,sigma)

    var_x = cv2.GaussianBlur(x**2, k, sigma) - mu_x**2
    var_y = cv2.GaussianBlur(y**2, k, sigma) - mu_y**2
    # 3. Calculate local covariance
    cov_xy = cv2.GaussianBlur(x*y,k,sigma)-mu_x*mu_y

    numerator = (2*mu_x*mu_y+C1)*(2*cov_xy+C2)

    denominator = (mu_x**2+mu_y**2+C1)*(var_x+var_y+C2)

    ssim_map = numerator / denominator

    f = kernel_size // 2

    ssim_map = ssim_map[
        f:x.shape[0]-f,
        f:x.shape[1]-f
    ]

    return np.mean(ssim_map)

def evaluate(image, denoised):
    """Evaluate denoising quality."""

    return {
        "MSE": mse(image, denoised),
        "RMSE": rmse(image, denoised),
        "PSNR": psnr(image, denoised),
        "SSIM": ssim(image, denoised)
    }