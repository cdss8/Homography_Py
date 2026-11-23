"""
    Indidvidual Project Research
    Juan Manuel Sialo 
    MSC - Parallel Image Procesing 
"""

import pickle, os, time
import numpy as np
import matplotlib.pyplot as plt
import cv2
from dotenv import load_dotenv
from pathlib import Path

# 0. Loading paths
load_dotenv()
images_dir = Path(os.getenv("IMAGES_DIR", "./neighborhood"))
results_dir = Path(os.getenv("RESULTS", "./neighborhood"))

# 1.Image keypoints - we need keypoints to detect matches  
def draw_keypoints(img, kp):
    image_keypoints = cv2.drawKeypoints(img, kp, None, color=(0,255,0), flags=0)
    cv2.imshow("Keypoints", image_keypoints)
    cv2.waitKey(0)

# 2. Draw matches - to draw those matches detected in  the previous0 function
# if 2 images and kp of those images match, returns a larger img (uniion of the matches), lets called it img3
def draw_matches(img1, kp1, img2, kp2, matches):
    img3 = cv2.drawnMatches(img1, kp1, img2, kp2, matches, None, flags=2)

# 3. Find reprojection error
# src_pts-source points,  dst_pts-destination points, M-homography matrix
def find_reprojection_error(src_pts, dst_pts, M):
    error = 0
    for i in range(len(src_pts)):
        src_pt = src_pts[i]
        dst_pt = dst_pts[i]
        src_pt = np.append(src_pt, 1)
        transformed_pt = M @ src_pt
        transformed_pt = transformed_pt/transformed_pt[2]
        transformed_pt = transformed_pt[0:2]
        error += np.linalg.norm(transformed_pt - dst_pt)
    reprojection_error = error/len(src_pts) #average reprojection error
    return reprojection_error

# 4. Method - "Stiching two images" using Homography matrix
# img2 merged to im1 using the homography matrix
def stitch_images(img1, img2, H):
    
    rows1, cols1 = img1.shape[:2]
    rows2, cols2 = img2.shape[:2]

    list_points_1      = np.float32([[0,0], [0,rows1], [cols1,rows1], [cols1,0]]).reshape(-1,1,2) #coordenates of img1
    temp_points   = np.float32([[0,0], [0,rows2], [cols2,rows2], [cols2,0]]).reshape(-1,1,2) #coordenates of img2
    
    list_points_2      = cv2.perspectiveTransform(temp_points, H) #calculation of transformation matrix
    points_concat = np.concatenate((list_points_1, list_points_2), axis=0)    

    [x_min, y_min]   = np.int32(points_concat.min(axis=0).ravel() - 0.5)
    [x_max, y_max]   = np.int32(points_concat.max(axis=0).ravel() + 0.5)
    translation_dist = [-x_min,-y_min]
    H_translation    = np.array([[1, 0, translation_dist[0]], [0, 1, translation_dist[1]], [0,0,1]])

    output_img = cv2.warpPerspective(img2, H_translation.dot(H), (x_max-x_min, y_max-y_min))
    output_img[translation_dist[1]:rows1+translation_dist[1], translation_dist[0]:cols1+translation_dist[0]] = img1

    return output_img


# 5. Main function for stitching the images "converting them into mosaics"
def build_mosaic(raw_image_list, #images to be stitiched into the mosaic
                 save_mosaic_dir, 
                 mosaic_base_name, 
                 num_features=10000, #number of keypoints
                 reproj_thresh=2.0, #repojection threshold in pixels 
                 flag_save=True):
    
    avg_repro_error = []  # list of average reprojection error
    matches_list    = []  # list of number of good matches at every stage
    sift            = cv2.SIFT_create(num_features)
    img_count       = 0
    
    # starting out with first image
    first_image = cv2.imread(raw_image_list.pop(0))
    height, width   = first_image.shape[:2]
    first_image     = cv2.resize(first_image, (int(width/4), int(height/4)))

    first_image = apply_hdr_contrast(first_image, clip_limit=6.0, tile_grid_size=(8, 8)) #Step 6
    
    stitched_mosaic = first_image
    img_count       += 1

    if flag_save:
        save_mosaic_dir.mkdir(parents=True, exist_ok=True)
        out_file = save_mosaic_dir / f"{mosaic_base_name}{img_count}.jpg" #saving the image and the counter interacted
        cv2.imwrite(str(out_file), stitched_mosaic) #save
    
    while raw_image_list:
        image_name = raw_image_list.pop(0)
        img_count  += 1
        print(f'Stitching for image {image_name}')
        
        image = cv2.imread(image_name)          
        height, width = image.shape[:2]        

        image = cv2.resize(image, (int(width/4), int(height/4)))
        image = apply_hdr_contrast(image, clip_limit=6.0, tile_grid_size=(8, 8)) #Step 6

        # Find the features
        kp1, des1 = sift.detectAndCompute(cv2.cvtColor(stitched_mosaic,cv2.COLOR_BGR2GRAY),None)  
        kp2, des2 = sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)

        # # Feature matching      
        FLANN_INDEX_KDTREE = 0
        index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
        search_params = dict(checks = 50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        matches = flann.knnMatch(des1,des2,k=2)

        # Store all good matches as per Lowe's ratio test
        good       = []
        all_points = []
        for m,n in matches:
            if m.distance < 8*n.distance:
                good.append(m)                
            all_points.append(m)        
        matches_list.append(len(good))

        # Find homography
        dst_pts = np.float32([ kp1[m.queryIdx].pt for m in good ]).reshape(-1,1,2)
        src_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)               
        H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_thresh)    #Handling camera rotation with RANSAC
        
        # Apply homography to current image and obtain the resultant mosaic
        stitched_mosaic = stitch_images(stitched_mosaic, image, H)
        if flag_save:
            save_mosaic_dir.mkdir(parents=True, exist_ok=True)
            out_file = save_mosaic_dir / f"{mosaic_base_name}{img_count}.jpg"
            cv2.imwrite(str(out_file), stitched_mosaic)      
 
        # Finding reprojection error
        cur_error = find_reprojection_error(src_pts, dst_pts, H)
        print(f'Current reprojection error {cur_error}')
        avg_repro_error.append(cur_error)
    return avg_repro_error


# 6. HDR contrast application - enhancing local contrast on BRG image 
def apply_hdr_contrast(img: np.ndarray, clip_limit: float = 6.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


# 7. CPU timing score
def cpu_benchmark(img: np.ndarray, iterations: int) -> dict:

    cpu_start = time.perf_counter()
    cpu_out = img
    for _ in range(iterations):
        cpu_out = cv2.GaussianBlur(img, (9, 9), sigmaX=2.0)
    cpu_elapsed_ms = (time.perf_counter() - cpu_start)*1000

    stats = {
        "iterations": iterations,
        "cpu_time_ms": round(cpu_elapsed_ms, 2),
    }
    print(f"\n[CPU:] {stats}")
    return stats


#User Input #
n = 5           #number of images to use
save_mosaic_dir  = results_dir
error_data_dir   = results_dir
mosaic_base_name = 'nbh-midium-HDR-handle'
flag_save        = True                     # whether to save mosaic on disc
dataset          = 'Kernel'
ftr_detector     = 'sift'
num_keypoints    = 10000
error_filename   = dataset+'_'+ftr_detector+'_'+str(num_keypoints)+'.pkl'

raw_image_list = sorted(images_dir.glob("*.jpg"))[:n]

if __name__ == '__main__':
    sample_img = cv2.imread(str(raw_image_list[0])) if raw_image_list else None

    error = build_mosaic(
        raw_image_list,
        save_mosaic_dir,
        mosaic_base_name,
        num_features=num_keypoints,
        flag_save=flag_save,
    )
    print(f'Error list {error}')

    error_data_dir.mkdir(parents=True, exist_ok=True)
    with open(error_data_dir / error_filename, 'wb') as f:
        pickle.dump(error, f)

    if sample_img is not None:
        bench = cpu_benchmark(sample_img, iterations=n)
        bench_path = error_data_dir / f"{dataset}_cpu_benchmark.txt"
        with open(bench_path, "w", encoding="utf-8") as f:
            for k, v in bench.items():
                f.write(f"{k}: {v}\n")

print(error)
plt.plot(error)
plt.xlabel('Number of images')
plt.ylabel('Average reprojection error')
plt.title('Average reprojection error vs Number of images')
plt.savefig(results_dir, dpi=300, bbox_inches="tight")
