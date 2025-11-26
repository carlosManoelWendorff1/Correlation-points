import cv2
import numpy as np

def verificar_mesmo_local(img1_path, img2_path,
                          output_matches="resultado_matches.jpg",
                          output_kp1="keypoints_img1.jpg",
                          output_kp2="keypoints_img2.jpg",
                          min_inliers=15):

    # --- 1. Ler imagens ---
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        raise Exception("Erro ao carregar uma das imagens.")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # --- 2. Detectar keypoints ---
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    # Salvar keypoints desenhados
    cv2.imwrite(output_kp1, cv2.drawKeypoints(img1, kp1, None))
    cv2.imwrite(output_kp2, cv2.drawKeypoints(img2, kp2, None))

    # --- 3. FLANN matcher ---
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    # --- 4. Lowe Ratio Test ---
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    if len(good) < 4:
        print("Poucos matches para calcular homografia.")
        return False, 0

    # --- 5. Calcular a Homografia com RANSAC ---
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    inliers = mask.ravel().tolist()

    # Contar inliers (matches realmente bons)
    inlier_matches = []
    for i, m in enumerate(good):
        if inliers[i] == 1:
            inlier_matches.append(m)

    print(f"Matches totais: {len(good)}")
    print(f"Inliers (bons de verdade): {len(inlier_matches)}")

    # --- 6. Desenhar somente os inliers ---
    resultado = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        inlier_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(output_matches, resultado)

    # --- 7. Decisão final ---
    mesmo_local = len(inlier_matches) >= min_inliers
    return mesmo_local, len(inlier_matches)

img1 = "igreja1.jpg"
img2 = "igreja2.jpg"

mesmo, qtd = verificar_mesmo_local(
    img1, img2,
    output_matches="resultado.jpg",
    output_kp1="kp1.jpg",
    output_kp2="kp2.jpg"
)

if mesmo:
    print(f"✔ As imagens são do mesmo local. Inliers: {qtd}")
else:
    print(f"✖ As imagens NÃO são do mesmo local. Inliers: {qtd}")
