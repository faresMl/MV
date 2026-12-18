import numpy as np
import cv2

def mean_filter(image, kernel_size=3):

    # Validate the kernel size
    assert kernel_size > 0 and kernel_size % 2 == 1

    # Calculate the required padding
    radius = kernel_size // 2

    # Convert to float to prevent numerical overflow
    image = image.astype(np.float64)

    # Reflect padding: height and width only
    padded = np.pad(
        image,
        ((radius, radius),
         (radius, radius),
         (0, 0)),
        mode="reflect"
    )

    # Get image dimensions
    height, width, channels = image.shape

    # Initialise the output image
    output = np.zeros_like(image)

    # Accumulate neighbouring pixel values
    for i in range(kernel_size):
        for j in range(kernel_size):

            output += padded[
                i:i + height,
                j:j + width,
                :
            ]

    # Calculate the arithmetic mean
    output = output / (kernel_size ** 2)

    return output


def gaussian_kernel(kernel_size=3, sigma=1.0):

    # Validate the input parameters
    assert kernel_size > 0 and kernel_size % 2 == 1
    assert np.isfinite(sigma) and sigma > 0

    # Calculate the kernel radius
    radius = kernel_size // 2

    # Generate coordinates relative to the centre
    coordinates = np.arange(-radius, radius + 1)

    # Generate two-dimensional coordinate matrices
    x, y = np.meshgrid(coordinates, coordinates)

    # Calculate the Gaussian weights
    kernel = np.exp(
        -(x**2 + y**2) / (2 * sigma**2)
    )

    # Normalise the kernel so its sum equals 1
    kernel = kernel / np.sum(kernel)

    return kernel


def gaussian_filter(image, kernel_size=3, sigma=1.0):

    # Generate our normalised Gaussian kernel
    kernel = gaussian_kernel(kernel_size, sigma)

    # Calculate the required padding
    radius = kernel_size // 2

    # Convert the image to floating-point values
    image = image.astype(np.float64)

    # Apply reflect padding to spatial dimensions
    padded = np.pad(
        image,
        ((radius, radius),
         (radius, radius),
         (0, 0)),
        mode="reflect"
    )

    # Retrieve the original image dimensions
    height, width, channels = image.shape

    # Initialise the output matrix
    output = np.zeros_like(image)

    # Perform Gaussian weighted summation
    for i in range(kernel_size):
        for j in range(kernel_size):

            output += kernel[i, j] * padded[
                i:i + height,
                j:j + width,
                :
            ]

    return output


def median_filter(image, kernel_size=3):

    # Validate the kernel size
    assert kernel_size > 0 and kernel_size % 2 == 1

    # Calculate the padding radius
    radius = kernel_size // 2

    # Convert to floating-point representation
    image = image.astype(np.float64)

    # Apply reflect padding
    padded = np.pad(
        image,
        ((radius, radius),
         (radius, radius),
         (0, 0)),
        mode="reflect"
    )

    # Retrieve original image dimensions
    height, width, channels = image.shape

    # Initialise the output image
    output = np.zeros_like(image)

    # Create sliding neighbourhoods
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kernel_size, kernel_size),
        axis=(0, 1)
    )

    # Calculate the index of the median value
    middle = (kernel_size ** 2) // 2

    # Process one image row at a time
    for row in range(height):

        # Flatten each neighbourhood independently
        neighborhoods = windows[row].reshape(
            width, channels, kernel_size ** 2
        )

        # Sort the intensities in each neighbourhood
        sorted_values = np.sort(neighborhoods, axis=-1)

        # Select the median intensity
        output[row] = sorted_values[:, :, middle]

    return output


def calculate_histogram(channel):

    # Validate input dimensions
    assert channel.ndim == 2
    assert channel.size > 0

    # Validate data type
    assert channel.dtype == np.uint8

    # Initialise 256 histogram bins
    histogram = np.zeros(256, dtype=np.int64)

    # Flatten the image channel
    pixels = channel.flatten()

    # Count every intensity occurrence
    np.add.at(histogram, pixels, 1)

    return histogram


def equalize_channel(channel):

    # Validate the input
    assert channel.ndim == 2
    assert channel.size > 0
    assert np.all(np.isfinite(channel))

    # Convert intensities to uint8
    channel = np.clip(
        np.round(channel), 0, 255
    ).astype(np.uint8)

    # Calculate the histogram
    histogram = calculate_histogram(channel)

    # Handle constant-intensity channels
    if np.count_nonzero(histogram) == 1:
        return channel.copy()

    # Calculate the probability distribution
    pdf = histogram.astype(np.float64) / channel.size

    # Calculate the cumulative distribution
    cdf = np.cumsum(pdf)

    # Find the minimum nonzero CDF
    cdf_min = cdf[cdf > 0][0]

    # Calculate the intensity transformation
    mapping = 255 * (cdf - cdf_min) / (1 - cdf_min)

    # Round and restrict the mapping to 0–255
    mapping = np.clip(
        np.round(mapping), 0, 255
    ).astype(np.uint8)

    # Apply the intensity transformation
    equalized = mapping[channel]

    return equalized


def equalize_rgb(image):

    # Validate the RGB image
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0

    # Extract the three colour channels
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]

    # Equalize each channel independently
    red_eq = equalize_channel(red)
    green_eq = equalize_channel(green)
    blue_eq = equalize_channel(blue)

    # Combine the equalized channels
    equalized = np.stack(
        [red_eq, green_eq, blue_eq],
        axis=-1
    )

    return equalized


def equalize_hsv(image):

    # Validate the RGB image
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert np.all(np.isfinite(image))

    # Convert to uint8
    rgb_image = np.clip(
        np.round(image), 0, 255
    ).astype(np.uint8)

    # Convert RGB to HSV
    hsv_image = cv2.cvtColor(
        rgb_image, cv2.COLOR_RGB2HSV
    )

    # Extract the value channel
    value = hsv_image[:, :, 2]

    # Skip equalisation if V is constant
    if value.min() == value.max():
        return rgb_image.copy()

    # Equalize only the value channel
    value_eq = equalize_channel(value)

    # Replace the original value channel
    hsv_image[:, :, 2] = value_eq

    # Convert back to RGB
    equalized = cv2.cvtColor(
        hsv_image, cv2.COLOR_HSV2RGB
    )

    return equalized


def stretch_channel(channel, gamma=1.0, s_min=0, s_max=255):

    # --------------------------------------------------
    # Validate the input
    # --------------------------------------------------
    assert channel.ndim == 2
    assert channel.size > 0
    assert np.all(np.isfinite(channel))
    assert np.isfinite(gamma) and gamma > 0
    assert 0 <= s_min < s_max <= 255

    # --------------------------------------------------
    # Convert to valid 8-bit intensities
    # This keeps compatibility with previous filters
    # --------------------------------------------------
    channel_uint8 = np.clip(
        np.round(channel), 0, 255
    ).astype(np.uint8)

    # --------------------------------------------------
    # Convert to float for mathematical operations
    # --------------------------------------------------
    channel_float = channel_uint8.astype(np.float64)

    # --------------------------------------------------
    # Find the minimum and maximum intensity
    # inside this channel
    # --------------------------------------------------
    r_min = channel_float.min()
    r_max = channel_float.max()

    # --------------------------------------------------
    # If the channel is constant, no stretching is needed
    # --------------------------------------------------
    if r_min == r_max:
        return channel_uint8.copy()

    # --------------------------------------------------
    # Apply the TA's gamma-based contrast stretching
    # s = s_min + ((r^gamma - r_min^gamma) /
    #             (r_max^gamma - r_min^gamma)) * (s_max - s_min)
    # --------------------------------------------------
    stretched = s_min + (
        (channel_float ** gamma - r_min ** gamma) /
        (r_max ** gamma - r_min ** gamma)
    ) * (s_max - s_min)

    # --------------------------------------------------
    # Clip to the valid output range and convert back
    # to uint8
    # --------------------------------------------------
    stretched = np.clip(
        np.round(stretched), s_min, s_max
    ).astype(np.uint8)

    return stretched


def stretch_rgb(image, gamma=1.0):

    # Validate the RGB image
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0

    # Extract the three colour channels
    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]

    # Stretch each channel independently
    red_stretched = stretch_channel(red, gamma)
    green_stretched = stretch_channel(green, gamma)
    blue_stretched = stretch_channel(blue, gamma)

    # Combine the stretched channels
    stretched = np.stack(
        [red_stretched, green_stretched, blue_stretched],
        axis=-1
    )

    return stretched


def stretch_hsv(image, gamma=1.0):

    # Validate the input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert np.all(np.isfinite(image))
    assert np.isfinite(gamma) and gamma > 0

    # Convert to uint8
    rgb_image = np.clip(
        np.round(image), 0, 255
    ).astype(np.uint8)

    # Convert RGB to HSV
    hsv_image = cv2.cvtColor(
        rgb_image, cv2.COLOR_RGB2HSV
    )

    # Extract the value channel
    value = hsv_image[:, :, 2]

    # Handle constant-value images
    if value.min() == value.max():
        return rgb_image.copy()

    # Apply contrast stretching to V only
    value_stretched = stretch_channel(value, gamma)

    # Replace the original value channel
    hsv_image[:, :, 2] = value_stretched

    # Convert back to RGB
    stretched = cv2.cvtColor(
        hsv_image, cv2.COLOR_HSV2RGB
    )

    return stretched


def normalize_hsv(image, target_mean=128, target_std=40):

    # Validate the input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert np.all(np.isfinite(image))
    assert 0 <= target_mean <= 255
    assert np.isfinite(target_std) and target_std > 0

    # Convert to uint8
    rgb_image = np.clip(
        np.round(image), 0, 255
    ).astype(np.uint8)

    # Convert RGB to HSV
    hsv_image = cv2.cvtColor(
        rgb_image, cv2.COLOR_RGB2HSV
    )

    # Extract V and convert to floating point
    value = hsv_image[:, :, 2].astype(np.float64)

    # Calculate per-image statistics
    mean = np.mean(value)
    std = np.std(value)

    # Handle constant-intensity images
    if std == 0:
        return rgb_image.copy()

    # Apply Z-score normalization
    z = (value - mean) / std

    # Apply the target mean and standard deviation
    normalized = target_mean + target_std * z

    # Clip and round to valid 8-bit intensities
    normalized = np.clip(
        np.round(normalized), 0, 255
    ).astype(np.uint8)

    # Replace only the V channel
    hsv_image[:, :, 2] = normalized

    # Convert back to RGB
    result = cv2.cvtColor(
        hsv_image, cv2.COLOR_HSV2RGB
    )

    return result


def resize_image(image, size):

    # Validate the input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert size in [128, 96, 64]

    # Get original dimensions
    height, width = image.shape[:2]

    # Select interpolation
    if height < size or width < size:
        interpolation = cv2.INTER_LINEAR
    else:
        interpolation = cv2.INTER_AREA

    # Direct square resizing
    resized = cv2.resize(
        image,
        (size, size),
        interpolation=interpolation
    )

    return resized


def preprocess_image(image, config):

    # --------------------------------------------------
    # 1. Validate the input image
    # --------------------------------------------------
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert image.dtype == np.uint8

    # --------------------------------------------------
    # 2. Read configuration parameters
    # --------------------------------------------------
    size = config["size"]

    smoothing = config.get("smoothing", None)
    kernel_size = config.get("kernel_size", 3)
    sigma = config.get("sigma", 1.0)

    enhancement = config.get("enhancement", None)
    color_space = config.get("color_space", "HSV")
    gamma = config.get("gamma", 1.0)

    normalization = config.get("normalization", False)
    target_mean = config.get("target_mean", 128)
    target_std = config.get("target_std", 40)

    # --------------------------------------------------
    # 3. Validate configuration parameters
    # --------------------------------------------------
    assert size in [128, 96, 64]
    assert smoothing in [None, "mean", "gaussian", "median"]
    assert enhancement in [None, "equalization", "stretching"]
    assert color_space in ["RGB", "HSV"]
    assert isinstance(normalization, bool)

    if smoothing is not None:
        assert kernel_size in [3, 5, 7, 9]

    if smoothing == "gaussian":
        assert sigma in [0.5, 1.0, 2.0]

    if enhancement == "stretching":
        assert gamma in [0.5, 1.0, 2.0]

    if normalization:
        assert 0 <= target_mean <= 255
        assert np.isfinite(target_std) and target_std > 0

    # --------------------------------------------------
    # 4. Stage 1: Resizing
    # --------------------------------------------------
    output = resize_image(image, size)

    # --------------------------------------------------
    # 5. Stage 2: Optional smoothing
    # --------------------------------------------------
    if smoothing == "mean":
        output = mean_filter(output, kernel_size)

    elif smoothing == "gaussian":
        output = gaussian_filter(output, kernel_size, sigma)

    elif smoothing == "median":
        output = median_filter(output, kernel_size)

    # --------------------------------------------------
    # 6. Convert to uint8 after smoothing
    # --------------------------------------------------
    output = np.clip(
        np.round(output), 0, 255
    ).astype(np.uint8)

    # --------------------------------------------------
    # 7. Stage 3: Optional contrast enhancement
    # --------------------------------------------------
    if enhancement == "equalization":

        if color_space == "RGB":
            output = equalize_rgb(output)

        else:
            output = equalize_hsv(output)

    elif enhancement == "stretching":

        if color_space == "RGB":
            output = stretch_rgb(output, gamma)

        else:
            output = stretch_hsv(output, gamma)

    # --------------------------------------------------
    # 8. Stage 4: Optional intensity normalization
    # --------------------------------------------------
    if normalization:
        output = normalize_hsv(
            output, target_mean, target_std
        )

    # --------------------------------------------------
    # 9. Verify final output properties
    # --------------------------------------------------
    assert output.shape == (size, size, 3)
    assert output.dtype == np.uint8

    return output


