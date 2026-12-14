import numpy as np

def mean_filter(image,kernel_size = 3):
    """
    Args:
        image: ndarray, shape (H, W) or (H, W, C)
        kernel_size: positive odd integer

    Returns:
        filtered_image: ndarray, same shape as image
    """
    H,W = image.shape[:2]
    s = kernel_size//2
    padding = np.pad(image, ((s,s),(s,s),(0,0)),mode = 'reflect')
    out = np.zeros(image.shape,dtype = float)
    for i in range(H):
        for j in range(W):
            patch = padding[i:i+kernel_size,j:j+kernel_size]
            mean = np.mean(patch,axis = (0,1))
            out[i,j] = mean
    out = out.astype(np.uint8)
    return out

def gaussian_kernel(kernel_size=3,sigma=1):
    """
    Args:
        kernel_size: positive odd integer
        sigma: spatial standard deviation

    Returns:
        kernel: ndarray, shape (kernel_size, kernel_size)
    """
    r = (kernel_size-1)//2
    x = np.arange(-r,r+1)
    y = np.arange(-r,r+1)
    X,Y = np.meshgrid(x,y)
    kernel = np.exp(-(X**2+Y**2)/(2*(sigma**2)))
    kernel = kernel/np.sum(kernel)
    return kernel

def gaussian_filter(image,kernel_size=3,sigma=1):
    kernel = gaussian_kernel(kernel_size,sigma).reshape(kernel_size,kernel_size,1)
    s = kernel_size//2
    padding = np.pad(image,((s,s),(s,s),(0,0)),mode = 'reflect')
    H,W = image.shape[:2]
    out = np.zeros(image.shape,dtype = float)
    for i in range(H):
        for j in range(W):
            patch = padding[i:i+kernel_size, j:j+kernel_size]
            out[i,j] = np.sum(patch*kernel,axis = (0,1))
    out = out.astype(np.uint8)
    return out
            
def median_filter(image, kernel_size=3):
    """
    Args:
        image: ndarray, shape (H, W, C)
        kernel_size: positive odd integer

    Returns:
        filtered_image: ndarray, same shape as image
    """
    H,W = image.shape[:2]
    s = kernel_size//2
    padding = np.pad(image, ((s,s),(s,s),(0,0)),mode = 'reflect')
    out = np.zeros(image.shape,dtype = float)
    for i in range(H):
        for j in range(W):
            patch = padding[i:i+kernel_size,j:j+kernel_size]
            median = np.median(patch,axis = (0,1))
            out[i,j] = median
    out = out.astype(np.uint8)
    return out

def bilateral_filter(image, kernel_size=5,
                     sigma_s=1, sigma_r=25):
    """
    Args:
        image: ndarray, shape (H, W, C)
        kernel_size: positive odd integer
        sigma_s: spatial standard deviation
        sigma_r: color standard deviation

    Returns:
        filtered_image: ndarray, same shape as image
    """
    image = image.astype('float')
    spatial_kernel = gaussian_kernel(kernel_size,sigma_s)
    r = kernel_size//2
    padding = np.pad(image,((r,r),(r,r),(0,0)),mode = 'reflect')
    out = np.zeros_like(image,dtype = float)
    H,W = image.shape[:2]
    for i in range(H):
        for j in range(W):
            patch = padding[i:i+kernel_size,j:j+kernel_size]
            center = patch[r,r].reshape(1,1,3)
            diff = patch-center
            distance = np.sum(diff**2,axis = 2)#沿着颜色通道求和
            color_kernel = np.exp(-distance/(2*sigma_r**2))
            kernel = spatial_kernel*color_kernel
            kernel = kernel/np.sum(kernel)
            kernel = kernel.reshape(kernel_size,kernel_size,1)
            out[i,j] = np.sum(patch*kernel,axis=(0,1))
    out = out.astype(np.uint8)
    return out