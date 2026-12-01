#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
int ankle_step = 3;
int ankle_threshold = 8;

// 从上向下寻找真实脚踝与倒影脚踝的明暗分层
int findAnkleAxis(const cv::Mat &hsv, const cv::Mat &feet_mask)
{
    int n = feet_mask.rows;
    const int step = ankle_step;
    const double threshold = ankle_threshold;
    if (n <= 2 * step + 4) return -1;

    cv::Mat v;
    cv::extractChannel(hsv, v, 2);
    std::vector<double> gradient(n, 0);
    for (int y = step; y < n - step; ++y)
    {
        double sum = 0;
        int count = 0;
        for (int x = 0; x < feet_mask.cols; ++x)
        {
            // 只比较上下均属于前景的像素，避免蓝色背景干扰
            if (feet_mask.at<uchar>(y - step, x) &&
                feet_mask.at<uchar>(y + step, x))
            {
                sum += int(v.at<uchar>(y + step, x)) -
                       int(v.at<uchar>(y - step, x));
                ++count;
            }
        }
        if (count >= 5) gradient[y] = sum / count;
    }

    // 脚底黑边：中下部最明显的由亮变暗
    int sole = n / 3;
    for (int y = sole + 1; y < n - step; ++y)
        if (gradient[y] < gradient[sole]) sole = y;

    // 真实脚踝：脚底上方由深褐色变黄色
    int y1 = -1;
    for (int y = step; y < sole; ++y)
        if (gradient[y] >= threshold &&
            (y1 < 0 || gradient[y] > gradient[y1])) y1 = y;

    // 先越过脚底黑边，找到倒影重新变亮的位置
    int bright = -1;
    for (int y = sole + 1; y < n - step; ++y)
        if (gradient[y] >= threshold &&
            (bright < 0 || gradient[y] > gradient[bright])) bright = y;

    // 倒影脚踝：再由黄色变为深褐色
    int y2 = -1;
    if (bright >= 0)
        for (int y = bright + 1; y < n - step; ++y)
            if (gradient[y] <= -threshold &&
                (y2 < 0 || gradient[y] < gradient[y2])) y2 = y;

    // 两处颜色分层不完整时，不切割
    if (y1 < 0 || y2 < 0 || gradient[sole] > -threshold) return -1;
    return (y1 + y2) / 2;
}

// 对照算法：仅使用 V 通道的绝对亮度阈值，寻找脚底暗边
int sole_v_threshold = 100;

int findSoleByV(const cv::Mat &hsv, const cv::Mat &feet_mask)
{
    cv::Mat v;
    cv::extractChannel(hsv, v, 2);
    bool seen_bright = false;
    for (int y = feet_mask.rows / 3; y < feet_mask.rows; ++y)
    {
        cv::Mat row_mask = feet_mask.row(y);
        if (cv::countNonZero(row_mask) < 5) continue;
        double brightness = cv::mean(v.row(y), row_mask)[0];
        if (brightness > sole_v_threshold)
            seen_bright = true;
        else if (seen_bright)
            return y;  // 第一个由亮到暗的阈值位置
    }
    return -1;
}

// 局部黑边：中心像素比上下邻域都暗，而不是固定 V 上限。
int local_contrast = 18;
int local_distance = 4;
int local_ratio = 20;

int findSoleByNeighborhood(const cv::Mat &hsv, const cv::Mat &feet_mask)
{
    cv::Mat v, smooth;
    cv::extractChannel(hsv, v, 2);
    cv::blur(v, smooth, cv::Size(3, 3));
    const int d = local_distance;
    int best_y = -1;
    int best_score = 0;
    for (int y = d + 1; y < v.rows - d - 1; ++y)
    {
        int valid = 0, votes = 0, score = 0;
        for (int x = 1; x < v.cols - 1; ++x)
        {
            // 黑色中心不必属于原始 HSV 掩码，否则真正的黑边可能被漏掉。
            if (!feet_mask.at<uchar>(y - d, x) ||
                !feet_mask.at<uchar>(y + d, x)) continue;
            ++valid;
            int center = v.at<uchar>(y, x);
            int above = smooth.at<uchar>(y - d, x);
            int below = smooth.at<uchar>(y + d, x);
            int contrast = std::min(above, below) - center;
            if (contrast >= local_contrast)
            {
                ++votes;
                score += contrast;
            }
        }
        // 至少 5 个像素，且达到指定邻域占比，避免孤立噪点。
        if (votes >= 5 && 100 * votes >= local_ratio * valid && score > best_score)
        {
            best_score = score;
            best_y = y;
        }
    }
    return best_y;
}

int main()
{
    // 创建
    cv::Mat img = cv::imread("./docs/naiwa1.png");
    cv::Mat gray_img;
    cv::Mat hsv_img;
    cv::Mat edges;
    cv::Mat mask;
    std::vector<std::vector<cv::Point>> contours;

    if (img.empty())
    {
        std::cout << "Failed to load image" << std::endl;
        return -1;
    }

    // 创建视频
    cv::VideoCapture cap("./docs/homework.mp4");
    if (!cap.isOpened())
    {
        std::cout << "Failed to open video" << std::endl;
        return -1;
    }

    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::createTrackbar("Ankle threshold", "Video", nullptr, 100);
    cv::setTrackbarPos("Ankle threshold", "Video", ankle_threshold);
    cv::createTrackbar("Ankle step", "Video", nullptr, 20);
    cv::setTrackbarPos("Ankle step", "Video", ankle_step);

    cv::namedWindow("V sole", cv::WINDOW_NORMAL);
    cv::createTrackbar("V threshold", "V sole", nullptr, 255);
    cv::setTrackbarPos("V threshold", "V sole", sole_v_threshold);
    cv::namedWindow("Local black sole", cv::WINDOW_NORMAL);
    cv::createTrackbar("Local contrast", "Local black sole", nullptr, 100);
    cv::setTrackbarPos("Local contrast", "Local black sole", local_contrast);
    cv::createTrackbar("Neighbor distance", "Local black sole", nullptr, 20);
    cv::setTrackbarPos("Neighbor distance", "Local black sole", local_distance);
    cv::createTrackbar("Vote percent", "Local black sole", nullptr, 100);
    cv::setTrackbarPos("Vote percent", "Local black sole", local_ratio);

    cv::resizeWindow("Video", 560, 420);
    cv::resizeWindow("V sole", 560, 420);
    cv::resizeWindow("Local black sole", 560, 420);
    cv::moveWindow("Video", 0, 40);
    cv::moveWindow("V sole", 570, 40);
    cv::moveWindow("Local black sole", 1140, 40);

    // Space 暂停/继续，暂停期间也重新计算当前帧。
    cv::Mat frame;
    bool paused = false;
    if (!cap.read(frame)) return -1;

    // 转化
    while (true)
    {
        img = frame.clone();
        ankle_threshold = std::max(1, cv::getTrackbarPos("Ankle threshold", "Video"));
        ankle_step = std::max(1, cv::getTrackbarPos("Ankle step", "Video"));
        local_distance = std::max(1, cv::getTrackbarPos("Neighbor distance", "Local black sole"));
        local_ratio = cv::getTrackbarPos("Vote percent", "Local black sole");
        cv::cvtColor(img, hsv_img, cv::COLOR_BGR2HSV);
        cv::inRange(
            hsv_img,
            cv::Scalar(0, 25, 25),
            cv::Scalar(45, 255, 255),
            mask);

        // 轮廓
        cv::findContours(
            mask,
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        // 三个算法使用同一份原始前景，互不影响
        cv::Mat v_mask = mask.clone();
        cv::Mat v_img = img.clone();
        cv::Mat local_mask = mask.clone();
        cv::Mat local_img = img.clone();
        local_contrast = std::max(1, cv::getTrackbarPos(
            "Local contrast", "Local black sole"));
        sole_v_threshold = cv::getTrackbarPos("V threshold", "V sole");

        for (int i = 0; i < contours.size(); i++)
        {
            if (cv::contourArea(contours[i]) > 100000)
            {
                cv::Rect rect = cv::boundingRect(contours[i]);
                // 搜索范围扩展到底部 25%，以包含真实与倒影脚踝
                int top = rect.y + static_cast<int>(rect.height * 0.75);
                cv::Rect feet(rect.x, top, rect.width,
                              rect.y + rect.height - top);
                cv::Mat feet_mask = mask(feet);
                // 暂时以外接矩形中心线分开左右脚
                int mid_x = feet_mask.cols / 2;
                if (mid_x > 0 && mid_x < feet_mask.cols)
                {
                    cv::Mat left = feet_mask.colRange(0, mid_x);
                    cv::Mat right = feet_mask.colRange(mid_x, feet_mask.cols);

                    // 使用原始 HSV 图像，左右脚独立检测颜色分层
                    cv::Mat feet_hsv = hsv_img(feet);
                    int left_axis = findAnkleAxis(
                        feet_hsv.colRange(0, mid_x), left);
                    int right_axis = findAnkleAxis(
                        feet_hsv.colRange(mid_x, feet_hsv.cols), right);

                    // V 通道对照组：独立裁剪左右脚底以下的倒影
                    cv::Mat v_feet = v_mask(feet);
                    cv::Mat v_left = v_feet.colRange(0, mid_x);
                    cv::Mat v_right = v_feet.colRange(mid_x, v_feet.cols);
                    int vl = findSoleByV(feet_hsv.colRange(0, mid_x), v_left);
                    int vr = findSoleByV(feet_hsv.colRange(mid_x, feet_hsv.cols), v_right);
                    if (vl >= 0 && vl + 1 < v_left.rows)
                        v_left.rowRange(vl + 1, v_left.rows).setTo(0);
                    if (vr >= 0 && vr + 1 < v_right.rows)
                        v_right.rowRange(vr + 1, v_right.rows).setTo(0);

                    // 局部黑边对照组，仍然独立处理左右脚。
                    cv::Mat local_feet = local_mask(feet);
                    cv::Mat local_left = local_feet.colRange(0, mid_x);
                    cv::Mat local_right = local_feet.colRange(mid_x, local_feet.cols);
                    int ll = findSoleByNeighborhood(
                        feet_hsv.colRange(0, mid_x), local_left);
                    int lr = findSoleByNeighborhood(
                        feet_hsv.colRange(mid_x, feet_hsv.cols), local_right);
                    if (ll >= 0 && ll + 1 < local_left.rows)
                        local_left.rowRange(ll + 1, local_left.rows).setTo(0);
                    if (lr >= 0 && lr + 1 < local_right.rows)
                        local_right.rowRange(lr + 1, local_right.rows).setTo(0);

                    if (left_axis >= 0 && left_axis + 1 < left.rows)
                        left.rowRange(left_axis + 1, left.rows).setTo(0);
                    if (right_axis >= 0 && right_axis + 1 < right.rows)
                        right.rowRange(right_axis + 1, right.rows).setTo(0);
                }
            }
        }
        // 保留切割前的 contours，单独提取切割后的轮廓
        std::vector<std::vector<cv::Point>> final_contours;
        cv::findContours(mask, final_contours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        bool drawn = false;
        for (int i = 0; i < final_contours.size(); i++)
        {
            if (cv::contourArea(final_contours[i]) > 100000)
            {
                cv::drawContours(img, final_contours, i,
                                 cv::Scalar(0, 0, 255), 2);
                drawn = true;
            }
        }

        // 如果切割导致主体轮廓消失，退回切割前的轮廓
        if (!drawn)
        {
            for (int i = 0; i < contours.size(); i++)
            {
                if (cv::contourArea(contours[i]) > 100000)
                    cv::drawContours(img, contours, i,
                                     cv::Scalar(0, 0, 255), 2);
            }
        }

        // 独立绘制 V 通道对照轮廓
        std::vector<std::vector<cv::Point>> v_contours;
        cv::findContours(v_mask, v_contours, cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);
        bool v_drawn = false;
        for (int i = 0; i < v_contours.size(); ++i)
        {
            if (cv::contourArea(v_contours[i]) > 100000)
            {
                cv::drawContours(v_img, v_contours, i, cv::Scalar(0, 0, 255), 2);
                v_drawn = true;
            }
        }
        if (!v_drawn)
        {
            for (int i = 0; i < contours.size(); ++i)
                if (cv::contourArea(contours[i]) > 100000)
                    cv::drawContours(v_img, contours, i, cv::Scalar(0, 0, 255), 2);
        }

        // 绘制第三组轮廓；主体消失时同样回退。
        std::vector<std::vector<cv::Point>> local_contours;
        cv::findContours(local_mask, local_contours, cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);
        bool local_drawn = false;
        for (int i = 0; i < local_contours.size(); ++i)
        {
            if (cv::contourArea(local_contours[i]) > 100000)
            {
                cv::drawContours(local_img, local_contours, i,
                                 cv::Scalar(0, 0, 255), 2);
                local_drawn = true;
            }
        }
        if (!local_drawn)
        {
            for (int i = 0; i < contours.size(); ++i)
                if (cv::contourArea(contours[i]) > 100000)
                    cv::drawContours(local_img, contours, i,
                                     cv::Scalar(0, 0, 255), 2);
        }

        // 显示视频
        cv::imshow("Video", img);
        cv::imshow("Local black sole", local_img);
        cv::imshow("V sole", v_img);
        int key = cv::waitKey(16);
        if (key == 'q' || key == 27) break;
        if (key == ' ') paused = !paused;
        if (key == 'r')
        {
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
        else if (!paused && !cap.read(frame))
        {
            // 循环播放，避免调参时视频播完直接退出。
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
    }
    cap.release();
    cv::destroyWindow("Video");
    cv::destroyWindow("V sole");
    cv::destroyWindow("Local black sole");
    return 0;
}
