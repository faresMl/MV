import numpy as np
import cv2

def color_moments(channel):

    # Validate the input channel
    assert channel.ndim == 2
    assert channel.size > 0
    assert channel.dtype == np.uint8

    # Convert to float to avoid arithmetic overflow
    values = channel.astype(np.float64)

    # Calculate population mean and standard deviation
    mean = np.mean(values)
    std = np.std(values)

    # Handle constant channels
    if std == 0:
        skewness = 0.0
        kurtosis = 0.0

    else:
        # Standardized pixel deviations
        z = (values - mean) / std

        # Third and fourth standardized moments
        skewness = np.mean(z ** 3)
        kurtosis = np.mean(z ** 4)

    # Return the four colour moments
    return np.array([mean, std, skewness, kurtosis],
                    dtype=np.float64)


def color_histogram(channel, bins, levels):

    # Validate input
    assert channel.ndim == 2
    assert channel.size > 0
    assert channel.dtype == np.uint8
    assert 1 <= bins <= levels
    assert channel.max() < levels

    # Convert to avoid arithmetic overflow
    values = channel.astype(np.int64)

    # Assign each pixel to its histogram bin
    bin_indices = (values * bins) // levels

    # Count pixels in each bin
    histogram = np.zeros(bins, dtype=np.float64)
    np.add.at(histogram, bin_indices.ravel(), 1)

    # L1 normalisation
    histogram = histogram / channel.size

    return histogram


def color_descriptor(image):

    # Validate RGB image
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.size > 0
    assert image.dtype == np.uint8

    # Convert RGB to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    features = []

    # 1. RGB moments: 12 features
    for c in range(3):
        features.append(color_moments(image[:, :, c]))

    # 2. HSV moments: 12 features
    for c in range(3):
        features.append(color_moments(hsv[:, :, c]))

    # 3. RGB histograms: 48 features
    for c in range(3):
        features.append(
            color_histogram(image[:, :, c], 16, 256)
        )

    # 4. Hue histogram: 18 features
    features.append(
        color_histogram(hsv[:, :, 0], 18, 180)
    )

    # Concatenate all features
    vector = np.concatenate(features)

    # Verify output
    assert vector.shape == (90,)
    assert np.all(np.isfinite(vector))

    return vector


def uniform_lbp_map(gray):

    # Validate grayscale image
    assert gray.ndim == 2
    assert gray.dtype == np.uint8
    assert min(gray.shape) >= 3

    P = 8
    R = 1

    gray = gray.astype(np.float64)

    height, width = gray.shape

    # Central pixel coordinates (exclude borders)
    y, x = np.mgrid[1:height-1, 1:width-1]

    center = gray[y, x]

    binary_patterns = []

    for p in range(P):

        # Circular neighbour coordinates
        theta = 2 * np.pi * p / P

        xn = x + R * np.cos(theta)
        yn = y - R * np.sin(theta)

        # Surrounding integer coordinates
        x0 = np.floor(xn).astype(int)
        y0 = np.floor(yn).astype(int)

        x1 = np.ceil(xn).astype(int)
        y1 = np.ceil(yn).astype(int)

        # Fractional distances
        a = xn - x0
        b = yn - y0

        # Bilinear interpolation
        neighbor = (
            (1-a) * (1-b) * gray[y0, x0]
            + a * (1-b) * gray[y0, x1]
            + (1-a) * b * gray[y1, x0]
            + a * b * gray[y1, x1]
        )

        # Binary comparison with numerical tolerance
        bit = (neighbor >= center - 1e-10)

        binary_patterns.append(bit)

    # Stack all eight binary comparisons
    bits = np.stack(binary_patterns, axis=-1)

    # Count circular binary transitions
    transitions = np.sum(
        bits != np.roll(bits, -1, axis=-1),
        axis=-1
    )

    # Count the number of ones
    ones = np.sum(bits, axis=-1)

    # Rotation-invariant uniform mapping
    lbp = np.where(transitions <= 2, ones, P + 1)

    return lbp.astype(np.uint8)


def lbp_histograms(lbp_map):

    # Validate LBP map
    assert lbp_map.ndim == 2
    assert lbp_map.dtype == np.uint8
    assert min(lbp_map.shape) >= 4
    assert lbp_map.max() <= 9

    features = []

    # 1. Global histogram
    global_hist = color_histogram(lbp_map, 10, 10)
    features.append(global_hist)

    # 2. Divide the map into four horizontal regions
    rows = np.array_split(lbp_map, 4, axis=0)

    # 3. Divide each region into four columns
    for row in rows:

        cells = np.array_split(row, 4, axis=1)

        for cell in cells:

            # Calculate a normalised regional histogram
            histogram = color_histogram(cell, 10, 10)
            features.append(histogram)

    # 4. Combine all 17 histograms
    vector = np.concatenate(features)

    assert vector.shape == (170,)
    assert np.all(np.isfinite(vector))

    return vector


def lbp_descriptor(image):

    # Validate the input RGB image
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8
    assert min(image.shape[:2]) >= 6

    # Convert RGB to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Calculate the uniform LBP map
    lbp_map = uniform_lbp_map(gray)

    # Extract global and regional histograms
    vector = lbp_histograms(lbp_map)

    # Verify output
    assert vector.shape == (170,)
    assert np.all(np.isfinite(vector))

    return vector


def quantize_gray(gray, levels=32):

    # Validate input
    assert gray.ndim == 2
    assert gray.size > 0
    assert gray.dtype == np.uint8
    assert isinstance(levels, (int, np.integer))
    assert 2 <= levels <= 256

    # Prevent integer overflow
    values = gray.astype(np.int64)

    # Uniform quantisation
    quantized = (values * levels) // 256

    return quantized.astype(np.uint8)


def calculate_glcm(quantized, dy, dx, levels=32):

    # Validate input
    assert quantized.ndim == 2
    assert quantized.dtype == np.uint8
    assert quantized.size > 0
    assert 2 <= levels <= 256
    assert quantized.max() < levels

    height, width = quantized.shape

    assert abs(dy) < height
    assert abs(dx) < width
    assert dy != 0 or dx != 0

    # Determine valid reference pixel boundaries
    y_start = max(0, -dy)
    y_end = min(height, height - dy)

    x_start = max(0, -dx)
    x_end = min(width, width - dx)

    # Extract reference pixels
    reference = quantized[
        y_start:y_end,
        x_start:x_end
    ]

    # Extract corresponding neighbouring pixels
    neighbor = quantized[
        y_start+dy:y_end+dy,
        x_start+dx:x_end+dx
    ]

    # Initialise GLCM
    matrix = np.zeros((levels, levels), dtype=np.float64)

    # Count intensity pairs
    np.add.at(
        matrix,
        (reference.ravel(), neighbor.ravel()),
        1
    )

    # Symmetric GLCM
    matrix = matrix + matrix.T

    # L1 normalisation
    matrix = matrix / matrix.sum()

    return matrix


def glcm_statistics(matrix):

    # Validate the normalised GLCM
    assert matrix.ndim == 2
    assert matrix.shape[0] == matrix.shape[1]
    assert matrix.size > 0
    assert np.all(np.isfinite(matrix))
    assert np.all(matrix >= 0)
    assert np.isclose(matrix.sum(), 1)

    levels = matrix.shape[0]

    # Generate intensity indices
    i, j = np.indices((levels, levels))

    # Squared intensity differences
    difference_squared = (i - j) ** 2

    # 1. Contrast
    contrast = np.sum(difference_squared * matrix)

    # 2. Homogeneity
    homogeneity = np.sum(
        matrix / (1 + difference_squared)
    )

    # 3. Energy
    energy = np.sqrt(np.sum(matrix ** 2))

    # 4. Correlation
    mean_i = np.sum(i * matrix)
    mean_j = np.sum(j * matrix)

    std_i = np.sqrt(
        np.sum((i - mean_i) ** 2 * matrix)
    )

    std_j = np.sqrt(
        np.sum((j - mean_j) ** 2 * matrix)
    )

    if std_i < 1e-15 or std_j < 1e-15:
        correlation = 1.0
    else:
        covariance = np.sum(
            (i - mean_i) * (j - mean_j) * matrix
        )

        correlation = covariance / (std_i * std_j)

    # 5. Entropy
    probabilities = matrix[matrix > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    # Combine the five statistics
    vector = np.array([
        contrast,
        homogeneity,
        energy,
        correlation,
        entropy
    ], dtype=np.float64)

    assert vector.shape == (5,)
    assert np.all(np.isfinite(vector))

    return vector


def glcm_descriptor(image):

    # Validate RGB input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8
    assert min(image.shape[:2]) >= 3

    # Convert RGB to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Quantise to 32 grey levels
    quantized = quantize_gray(gray, levels=32)

    features = []

    # Process both distances
    for d in [1, 2]:

        # Four directional offsets
        offsets = [
            (0, d),
            (-d, d),
            (-d, 0),
            (-d, -d)
        ]

        for dy, dx in offsets:

            # Construct the GLCM
            matrix = calculate_glcm(
                quantized, dy, dx, levels=32
            )

            # Extract five statistics
            statistics = glcm_statistics(matrix)

            features.append(statistics)

    # Concatenate all statistics
    vector = np.concatenate(features)

    # Validate final descriptor
    assert vector.shape == (40,)
    assert np.all(np.isfinite(vector))

    return vector


def hog_gradients(gray):

    # Validate input
    assert gray.ndim == 2
    assert gray.dtype == np.uint8
    assert min(gray.shape) >= 3

    # Convert to floating-point representation
    gray = gray.astype(np.float64)

    # Initialise gradient matrices
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)

    # Horizontal central difference
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]

    # Vertical central difference
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    # Gradient magnitude
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Unsigned gradient orientation in degrees
    orientation = np.degrees(np.arctan2(gy, gx))
    orientation = orientation % 180

    return gx, gy, magnitude, orientation


def hog_cell_histograms(magnitude, orientation):

    # Validate input
    assert magnitude.ndim == 2
    assert magnitude.shape == orientation.shape
    assert np.all(np.isfinite(magnitude))
    assert np.all(np.isfinite(orientation))
    assert np.all(magnitude >= 0)
    assert np.all(orientation >= 0)
    assert np.all(orientation < 180)

    cell_size = 8
    bins = 9
    bin_width = 180 / bins

    height, width = magnitude.shape

    assert min(height, width) >= cell_size
    assert height % cell_size == 0
    assert width % cell_size == 0

    # Number of spatial cells
    cells_y = height // cell_size
    cells_x = width // cell_size

    # Initialise cell histograms
    histograms = np.zeros(
        (cells_y, cells_x, bins),
        dtype=np.float64
    )

    # Calculate continuous orientation bin positions
    position = orientation / bin_width - 0.5

    # Find neighbouring bins
    lower = np.floor(position).astype(np.int64)

    # Calculate interpolation weights
    fraction = position - lower

    weight_lower = 1 - fraction
    weight_upper = fraction

    # Circular wrapping
    lower_bin = lower % bins
    upper_bin = (lower + 1) % bins

    # Determine spatial cell of every pixel
    rows, cols = np.indices((height, width))

    cell_y = rows // cell_size
    cell_x = cols // cell_size

    # Vote into the lower orientation bin
    np.add.at(
        histograms,
        (
            cell_y.ravel(),
            cell_x.ravel(),
            lower_bin.ravel()
        ),
        (magnitude * weight_lower).ravel()
    )

    # Vote into the upper orientation bin
    np.add.at(
        histograms,
        (
            cell_y.ravel(),
            cell_x.ravel(),
            upper_bin.ravel()
        ),
        (magnitude * weight_upper).ravel()
    )

    return histograms


def l2_hys_normalize(vector):

    # Validate input
    assert vector.ndim == 1
    assert vector.size > 0
    assert np.all(np.isfinite(vector))
    assert np.all(vector >= 0)

    epsilon = 1e-5
    threshold = 0.2

    # First L2 normalisation
    normalized = vector / np.sqrt(
        np.sum(vector ** 2) + epsilon ** 2
    )

    # Clip dominant values
    clipped = np.minimum(normalized, threshold)

    # Second L2 normalisation
    normalized = clipped / np.sqrt(
        np.sum(clipped ** 2) + epsilon ** 2
    )

    return normalized


def hog_blocks(histograms):

    # Validate input
    assert histograms.ndim == 3
    assert histograms.shape[2] == 9
    assert np.all(np.isfinite(histograms))
    assert np.all(histograms >= 0)

    cells_y, cells_x, bins = histograms.shape

    block_size = 2
    stride = 1

    assert cells_y >= block_size
    assert cells_x >= block_size

    # Calculate number of blocks
    blocks_y = (cells_y - block_size) // stride + 1
    blocks_x = (cells_x - block_size) // stride + 1

    features_per_block = block_size ** 2 * bins

    # Initialise output array
    blocks = np.zeros(
        (blocks_y, blocks_x, features_per_block),
        dtype=np.float64
    )

    # Construct overlapping blocks
    for by in range(blocks_y):

        for bx in range(blocks_x):

            y = by * stride
            x = bx * stride

            # Extract four neighbouring cell histograms
            block = histograms[
                y:y + block_size,
                x:x + block_size,
                :
            ]

            # Convert to a 36-dimensional vector
            vector = block.ravel()

            # Normalise and store the block
            blocks[by, bx] = l2_hys_normalize(vector)

    return blocks


def hog_descriptor(image):

    # Validate RGB input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8

    height, width = image.shape[:2]

    assert min(height, width) >= 16
    assert height % 8 == 0
    assert width % 8 == 0

    # Convert RGB to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Calculate gradients
    gx, gy, magnitude, orientation = hog_gradients(gray)

    # Construct cell histograms
    histograms = hog_cell_histograms(
        magnitude, orientation
    )

    # Construct and normalise overlapping blocks
    blocks = hog_blocks(histograms)

    # Flatten all blocks
    vector = blocks.ravel()

    # Calculate expected feature count
    expected_features = (
        (height // 8 - 1) *
        (width // 8 - 1) *
        36
    )

    # Validate final descriptor
    assert vector.shape == (expected_features,)
    assert np.all(np.isfinite(vector))
    assert np.all(vector >= 0)

    return vector


def reconstruct_hog_cells(blocks):

    # Validate input
    assert blocks.ndim == 3
    assert blocks.shape[2] == 36
    assert np.all(np.isfinite(blocks))
    assert np.all(blocks >= 0)

    blocks_y, blocks_x, _ = blocks.shape

    # Recover original cell grid dimensions
    cells_y = blocks_y + 1
    cells_x = blocks_x + 1

    # Initialise accumulated histograms and counts
    cell_sums = np.zeros(
        (cells_y, cells_x, 9),
        dtype=np.float64
    )

    cell_counts = np.zeros(
        (cells_y, cells_x),
        dtype=np.int64
    )

    # Reconstruct normalised cell histograms
    for y in range(blocks_y):
        for x in range(blocks_x):

            # Recover the four cell histograms
            block = blocks[y, x].reshape(2, 2, 9)

            # Accumulate normalised cell representations
            cell_sums[y:y+2, x:x+2, :] += block

            # Count the contributions to each cell
            cell_counts[y:y+2, x:x+2] += 1

    # Ensure every cell received a contribution
    assert np.all(cell_counts > 0)

    # Average overlapping cell representations
    normalized_cells = (
        cell_sums / cell_counts[:, :, None]
    )

    return normalized_cells


def pool_hog_cells(normalized_cells):

    # Validate input
    assert normalized_cells.ndim == 3
    assert normalized_cells.shape[2] == 9
    assert np.all(np.isfinite(normalized_cells))
    assert np.all(normalized_cells >= 0)

    cells_y, cells_x, bins = normalized_cells.shape

    grid_size = 4

    assert min(cells_y, cells_x) >= grid_size
    assert cells_y % grid_size == 0
    assert cells_x % grid_size == 0

    # Calculate region dimensions
    region_height = cells_y // grid_size
    region_width = cells_x // grid_size

    # Initialise pooled histograms
    pooled = np.zeros(
        (grid_size, grid_size, bins),
        dtype=np.float64
    )

    # Average pooling within each spatial region
    for y in range(grid_size):
        for x in range(grid_size):

            y_start = y * region_height
            x_start = x * region_width

            # Extract region
            region = normalized_cells[
                y_start:y_start + region_height,
                x_start:x_start + region_width,
                :
            ]

            # Average spatially, preserving orientation bins
            pooled[y, x] = np.mean(
                region, axis=(0, 1)
            )

    return pooled


def pooled_hog_descriptor(image):

    # Validate RGB input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8

    height, width = image.shape[:2]

    assert min(height, width) >= 32
    assert height % 32 == 0
    assert width % 32 == 0

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Calculate gradients
    gx, gy, magnitude, orientation = hog_gradients(gray)

    # Construct raw cell histograms
    histograms = hog_cell_histograms(
        magnitude, orientation
    )

    # Construct L2-Hys normalised blocks
    blocks = hog_blocks(histograms)

    # Reconstruct normalised cell histograms
    normalized_cells = reconstruct_hog_cells(blocks)

    # Perform regional average pooling
    pooled = pool_hog_cells(normalized_cells)

    # Flatten the pooled histograms
    vector = pooled.ravel()

    # Validate final descriptor
    assert vector.shape == (144,)
    assert np.all(np.isfinite(vector))
    assert np.all(vector >= 0)

    return vector


def handcrafted_descriptor(image):

    # Validate RGB input
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.dtype == np.uint8

    height, width = image.shape[:2]

    assert height == width
    assert height in [128, 96, 64]

    # 1. Colour features
    color_features = color_descriptor(image)

    # 2. LBP features
    lbp_features = lbp_descriptor(image)

    # 3. GLCM features
    glcm_features = glcm_descriptor(image)

    # 4. Shared HOG computation
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    gx, gy, magnitude, orientation = hog_gradients(gray)

    histograms = hog_cell_histograms(
        magnitude, orientation
    )

    blocks = hog_blocks(histograms)

    # Full HOG features
    hog_features = blocks.ravel()

    # 5. Pooled HOG features
    normalized_cells = reconstruct_hog_cells(blocks)

    pooled = pool_hog_cells(normalized_cells)

    pooled_hog_features = pooled.ravel()

    # Concatenate all five feature families
    vector = np.concatenate([
        color_features,
        lbp_features,
        glcm_features,
        hog_features,
        pooled_hog_features
    ])

    # Expected total feature count
    expected_features = (
        90 + 170 + 40
        + (height // 8 - 1) * (width // 8 - 1) * 36
        + 144
    )

    # Validate final descriptor
    assert vector.shape == (expected_features,)
    assert np.all(np.isfinite(vector))

    return vector


