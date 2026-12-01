#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
// 分别寻找真实脚踝和倒影脚踝的局部最小宽度
int findAnkleAxis(const cv::Mat &feet_mask)
{
    int n = feet_mask.rows;
    if (n < 4) return -1;

    std::vector<int> widths(n);
    for (int y = 0; y < n; ++y)
        widths[y] = cv::countNonZero(feet_mask.row(y));

    int middle = n / 2;
    int y1 = -1, y2 = -1;
    for (int y = 1; y < n - 1; ++y)
    {
        // 排除背景和非极小值，允许平坦的极小值
        if (widths[y] == 0 || widths[y] > widths[y - 1] ||
            widths[y] > widths[y + 1] ||
            (widths[y] == widths[y - 1] && widths[y] == widths[y + 1]))
            continue;

        // 上半区找真实脚踝，下半区找倒影脚踝
        if (y < middle)
        {
            if (y1 == -1 || widths[y] < widths[y1])
                y1 = y;
        }
        else
        {
            if (y2 == -1 || widths[y] < widths[y2])
                y2 = y;
        }
    }

    if (y1 == -1 || y2 == -1) return -1;
    return (y1 + y2) / 2;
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

    // 转化
    while (cap.read(img))
    {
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

                    // 放大原始脚部图像后重新进行 HSV 筛选
                    const int scale = 4;
                    cv::Mat enlarged, enlarged_hsv, enlarged_mask;
                    cv::resize(img(feet), enlarged, cv::Size(),
                               scale, scale, cv::INTER_CUBIC);
                    cv::cvtColor(enlarged, enlarged_hsv, cv::COLOR_BGR2HSV);
                    cv::inRange(enlarged_hsv, cv::Scalar(0, 25, 25),
                                cv::Scalar(45, 255, 255), enlarged_mask);

                    // 在放大后的图像中独立寻找左右脚的镜像轴
                    int enlarged_mid = mid_x * scale;
                    int left_axis = findAnkleAxis(
                        enlarged_mask.colRange(0, enlarged_mid));
                    int right_axis = findAnkleAxis(
                        enlarged_mask.colRange(enlarged_mid, enlarged_mask.cols));

                    // 将切割高度还原到原图坐标，保留 -1 失败标记
                    if (left_axis >= 0) left_axis /= scale;
                    if (right_axis >= 0) right_axis /= scale;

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

        // 显示视频
        cv::imshow("Video", img);
        if (cv::waitKey(16.66) == 'q')
            break;
    }
    cap.release();
    cv::destroyWindow("Video");
    return 0;
}
