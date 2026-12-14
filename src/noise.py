import numpy as np

def add_gaussian_noise(image,sigma=25,mean=0):
    """
    Args:
        image: ndarray, shape (H, W) or (H, W, C)
        sigma: standard deviation of noise
        mean: mean of noise

    Returns:
        noisy_image: ndarray, same shape as image
    """
    image = image.astype('float')
    noise = np.random.normal(mean,sigma,size = image.shape)
    image_noisy = image + noise
    image_noisy = np.clip(image_noisy,0,255)
    image_noisy = image_noisy.astype(np.uint8)
    return image_noisy

def add_salt_pepper_noise(image, probability=0.1):
    """
    Args:
        image: ndarray, shape (H, W) or (H, W, C)
        probability: total probability of corruption

    Returns:
        noisy_image: ndarray, same shape as image
    """
    H,W = image.shape[:2]
    uniform = np.random.rand(H,W)
    image_noise= image.copy()#注意这里不能直接赋值，否则修改原始数据
    mask1 = uniform<probability/2
    image_noise[mask1] = 0
    mask2 = (uniform>=probability/2)&(uniform<probability)
    image_noise[mask2] = 255
    return image_noise


