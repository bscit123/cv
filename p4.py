import cv2
img = cv2.imread(r"C:\Users\HP\Downloads\damon.jpg")

cv2.imshow("Original",img)

gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow("Gray",gray)

resize = cv2.resize(img,(600,400))
cv2.imshow("Resize",resize)

(h,w) = img.shape[:2]
M = cv2.getRotationMatrix2D((w//2,h//2),45,1)
rot = cv2.warpAffine(img,M,(w,h))
cv2.imshow("Rotate",rot)

crop = img[50:200,100:300]
cv2.imshow("Crop",crop)

cv2.waitKey(0)
cv2.destroyAllWindows()

