def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    from numpy import sqrt

    stride = image_size / feature_size

    ans = []

    for i in range(feature_size):
        for j in range(feature_size):

            cx = stride * (j +0.5)
            cy = stride * (i+0.5)

            for s in scales:
                for r in aspect_ratios:

                    w = s * sqrt(r)
                    h = s / sqrt(r)

                    x1,x2 = cx - w/2, cx+w/2
                    y1,y2 = cy - h/2 , cy +h/2

                    ans.append([x1, y1, x2, y2])

    return ans