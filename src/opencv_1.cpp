#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
// 利用真实脚踝与倒影脚踝的局部宽度极小值估计地面分界线
int findAnkleAxis(const cv::Mat &feet_mask, int scale)
{
    int n = feet_mask.rows;
    if (n < 12 * scale) return -1;
    cv::Mat widths(n, 1, CV_32F);
    for (int y = 0; y < n; ++y)
        widths.at<float>(y, 0) = cv::countNonZero(feet_mask.row(y));

    // 放大后仍使用 9 点平滑，尝试保留更细的局部极小值
    cv::GaussianBlur(widths, widths, cv::Size(1, 9), 0, 0,
                     cv::BORDER_REPLICATE);
    std::vector<int> minima;
    for (int y = 4 * scale; y < n - 4 * scale; ++y)
    {
        float v = widths.at<float>(y, 0);
        if (v <= widths.at<float>(y - 1, 0) &&
            v < widths.at<float>(y + 1, 0))
            minima.push_back(y);
    }

    int best_y = -1;
    double best_score = -1;
    for (int i : minima)
    {
        for (int j : minima)
        {
            int d = j - i;
            int mid = (i + j) / 2;
            if (d < std::max(12.0 * scale, n * 0.22) || d > n * 0.85 ||
                mid < n * 0.25 || mid > n * 0.8)
                continue;

            float a = widths.at<float>(i, 0);
            float b = widths.at<float>(j, 0);
            float lo = std::max(a, b);
            float low = std::min(a, b);
            float hi = lo;
            for (int y = i; y <= j; ++y)
                hi = std::max(hi, widths.at<float>(y, 0));

            // 两个脚踝宽度应相近，中间应存在明显变宽的脚掌
            if (low < 5 * scale || low < 0.5 * lo || hi < 1.35 * lo ||
                lo > 0.42 * feet_mask.cols)
                continue;

            double diff = 0, total = 0;
            for (int k = 0; k < mid - i; ++k)
            {
                float left = widths.at<float>(i + k, 0);
                float right = widths.at<float>(j - k, 0);
                diff += std::abs(left - right);
                total += std::max(left, right);
            }
            double symmetry = 1.0 - diff / std::max(1.0, total);
            if (symmetry < 0.65) continue;

            double score = symmetry * (hi - lo) * d;
            if (score > best_score)
            {
                best_score = score;
                best_y = mid;
            }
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
                        enlarged_mask.colRange(0, enlarged_mid), scale);
                    int right_axis = findAnkleAxis(
                        enlarged_mask.colRange(enlarged_mid, enlarged_mask.cols), scale);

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
        cv::findContours(mask, contours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        for (int i = 0; i < contours.size(); i++)
        {
            if (cv::contourArea(contours[i]) > 100000)
            {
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
