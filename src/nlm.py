import numpy as np

def non_local_means_pixelwise(image,
                              patch_size=3,
                              search_size=11,
                              sigma=25,
                              h=25):
    """
    Pixelwise Non-Local Means image denoising.

    Args:
        image: ndarray, shape (H, W, C), pixel range [0, 255]
        patch_size: positive odd integer, size of comparison patches
        search_size: positive odd integer, size of the search window
        sigma: standard deviation of Gaussian noise
        h: filtering parameter controlling weight decay

    Returns:
        denoised_image: uint8 ndarray, same shape as input
    """
    image = image.astype('float')
    out = np.zeros_like(image,dtype = float)
    f = patch_size//2
    r = search_size//2
    padding = np.pad(image,((f,f),(f,f),(0,0)),mode = 'reflect')
    H,W = image.shape[:2]
    for i in range(H):
        for j in range(W):
            B = padding[i:i+2*f+1,j:j+2*f+1]
            C = 0.0
            value = np.zeros(3,dtype = float)
            max_weight = 0.0
            for m in range(max(0,i-r), min(H,i+r+1)):
                for n in range(max(0,j-r), min(W,j+r+1)):
                    if m==i and n==j:continue
                    Q = padding[m:m+2*f+1,n:n+2*f+1]
                    distance = np.mean((B-Q)**2)
                    weight = np.exp(-max(distance-2*(sigma**2),0)/(h**2))
                    C += weight
                    value += weight*image[m,n]
                    if weight>=max_weight:
                        max_weight = weight
            C+= max_weight
            value += max_weight*image[i,j]
            out[i,j] = value/C if C>0 else image[i,j]

    out = out.astype(np.uint8)

    return out

def non_local_means_patchwise(image,
                              patch_size=3,
                              search_size=11,
                              sigma=25,
                              h=25):
    """
    Patchwise Non-Local Means image denoising
    with overlapping patch aggregation.

    Args:
        image: ndarray, shape (H, W, C), pixel range [0, 255]
        patch_size: positive odd integer, size of comparison patches
        search_size: positive odd integer, size of the search window
        sigma: standard deviation of Gaussian noise
        h: filtering parameter controlling weight decay

    Returns:
        denoised_image: uint8 ndarray, same shape as input
    """
    image = image.astype('float')
    f = patch_size//2
    r = search_size//2
    padding = np.pad(image,((f,f),(f,f),(0,0)),mode = 'reflect')
    out = np.zeros_like(padding,dtype = float)
    count = np.zeros(padding.shape[:2],dtype=float)
    H,W = image.shape[:2]
    for i in range(H):
        for j in range(W):
            B = padding[i:i+2*f+1,j:j+2*f+1]
            C = 0.0
            value = np.zeros_like(B,dtype = float)
            max_weight = 0.0
            for m in range(max(0,i-r), min(H,i+r+1)):
                for n in range(max(0,j-r), min(W,j+r+1)):
                    if m==i and n==j:continue
                    Q = padding[m:m+2*f+1,n:n+2*f+1]
                    distance = np.mean((B-Q)**2)
                    weight = np.exp(-max(distance-2*(sigma**2),0)/(h**2))
                    C += weight
                    value += weight*Q
                    if weight>=max_weight:
                        max_weight = weight
            C+= max_weight
            value += max_weight*B
            B_hat = value/C if C>0 else B
            out[i:i+2*f+1,j:j+2*f+1] += B_hat
            count[i:i+2*f+1,j:j+2*f+1] +=1
    out = out[f:f+H,f:f+W]
    count = count[f:f+H,f:f+W]
    out = out / count.reshape(H, W, 1)
    out = out.astype(np.uint8)

    return out