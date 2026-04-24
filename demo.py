import cv2
import logging
logging.basicConfig(level=logging.DEBUG) #chenlu

from scale_estimator.sfm.colmap import COLMAPProject
from scale_estimator.utils import get_transformation_between_clouds,get_corners_at_origin

project = COLMAPProject('./outdoor', ) # door
# /sparse/0
target_id = 7
aruco_size = 0.2 #.15
aruco_results = project.detect_markers(dict_type=cv2.aruco.DICT_4X4_50)

# Get 3D corners for normalization
target_corners_3d = aruco_results[target_id]
print(target_corners_3d) 

# Calculate 4x4 transform with scaling so tag is at the origin 
transform, c = get_transformation_between_clouds(target_corners_3d, get_corners_at_origin(side_length=aruco_size))

# Apply normalization to the project
print("Normalizing poses and 3D points...")
project.transform(transform, c)
project.save("./transformed_output/")
