TAG_COLOURS = {
    0: (0, 0, 255),
    1: (0, 255, 0),
    2: (255, 0, 0),
}

# Physical tag side length supplied to the detector for pose estimation. (Unit: meter)
TAG_SIZE = 0.148

# Reference pixel coordinates of the default ROI with a constant z=1.
# Corner order is top-left, top-right, bottom-right, bottom-left.
APRIL_TAGS_ROI_3D_DICT = {
#    "passenger":[[838,1299,1],[2271,1299,1],[2271,2570,1],[838,2570,1]] 
#s25
    #c2
    "passenger" : [[1387.82,759.21,1],[2483.50,771.20,1],[2458.70,1143.80,1],[1386.90,1131.79,1]]
    # "passenger" : [[1389.40,777.80,1],[2454.00,805.40,1],[2444.12,1157.24,1],[1387.95,1141.05,1]]
    #tag
    # "passenger" :[[1194.20,1362.25,1],[1934.17,1373.21,1],[1895.57,2380.34,1], [1196.56,2391.63,1]]
    #cc
    # "passenger": [[900.70,282.40,1],[1138.71,306.94,1],[1080.62,631.53,1],[873.71,609.87,1]]
}

# Default image-space outlines used when no usable pose is available.
# Corner order is top-left, top-right, bottom-right, bottom-left.
APRIL_TAGS_ROI_2D_DICT = {
#    "passenger":[[838,1299],[2271,1299],[2271,2570],[838,2570]],
#s25
    #c2
   "passenger" : [[1387.82,759.21],[2483.50,771.20],[2458.70,1143.80],[1386.90,1131.79]]
    #  "passenger" : [[1389.40,777.80],[2454.00,805.40],[2444.12,1157.24],[1387.95,1141.05]]
   #tag
#    "passenger" :[[1194.20,1362.25],[1934.17,1373.21],[1895.57,2380.34], [1196.56,2391.63]]
    #cc
    # "passenger": [[900.70,282.40],[1138.71,306.94],[1080.62,631.53],[873.71,609.87]]

}


APRIL_TAGS_ROI_COLOURS = {"center": (0, 255, 255), "passenger": (255, 0, 255), "driver": (255, 0, 0), "back1": (255, 255, 0), "back2": (255, 255, 0), "back3": (255, 255, 0)}

# Fixed output rectangle width and height in pixels, keyed by ROI name.
APRIL_TAGS_ROI_DIMENSIONS = {
    "center": [125, 210],
    "passenger": [272, 558],
    "driver": [300, 550],
    "back1": [400, 250],
    "back2": [400, 250],
    "back3": [400, 250]
}

DEFAULT_ROI = {
  "passenger":[[1387.82,759.21],[2483.50,771.20],[2458.70,1143.80],[1386.90,1131.79]]
  
}
