#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
// 利用真实脚踝与倒影脚踝的局部宽度极小值估计地面分界线
int findAnkleAxis(const cv::Mat &feet_mask)
{
    int n = feet_mask.rows;
    if (n < 12) return -1;
    cv::Mat widths(n, 1, CV_32F);
    for (int y = 0; y < n; ++y)
        widths.at<float>(y, 0) = cv::countNonZero(feet_mask.row(y));

    // 平滑宽度曲线，减少像素噪声产生的假极小值
    cv::GaussianBlur(widths, widths, cv::Size(1, 9), 0, 0,
                     cv::BORDER_REPLICATE);
    std::vector<int> minima;
    for (int y = 4; y < n - 4; ++y)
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
            if (d < std::max(12.0, n * 0.22) || d > n * 0.85 ||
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
            if (low < 5 || low < 0.5 * lo || hi < 1.35 * lo ||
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
                // true: 脚踝镜像法；false: 上一版逐列黑线切割
                const bool use_ankle_symmetry = true;
                if (use_ankle_symmetry)
                {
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

                        // 左右脚分别寻找镜像轴，互不影响
                        int left_axis = findAnkleAxis(left);
                        int right_axis = findAnkleAxis(right);

                        if (left_axis >= 0 && left_axis + 1 < left.rows)
                            left.rowRange(left_axis + 1, left.rows).setTo(0);
                        if (right_axis >= 0 && right_axis + 1 < right.rows)
                            right.rowRange(right_axis + 1, right.rows).setTo(0);
                    }
                }
                else
                {
                    // 只修改主体底部 15% 的掩码
                    int feet_top = rect.y + static_cast<int>(rect.height * 0.85);
                    cv::Rect feet(rect.x, feet_top, rect.width,
                                  rect.y + rect.height - feet_top);
    
                    cv::Mat v;
                    cv::extractChannel(hsv_img, v, 2);
                    cv::Mat feet_v = v(feet);
    
                    // 提取脚底的低明度边界
                    cv::Mat black_mask;
                    cv::inRange(feet_v, cv::Scalar(0), cv::Scalar(30), black_mask);
                    cv::Mat kernel_black = cv::getStructuringElement(
                        cv::MORPH_RECT, cv::Size(9, 3));
                    cv::morphologyEx(black_mask, black_mask,
                                     cv::MORPH_CLOSE, kernel_black);
                    cv::imshow("Black", black_mask);
    
                    // 每列独立寻找脚底边界，只清除边界下方的像素
                    cv::Mat feet_mask = mask(feet);
                    for (int x = 0; x < black_mask.cols; ++x)
                    {
                        for (int y = 0; y < black_mask.rows; ++y)
                        {
                            if (black_mask.at<uchar>(y, x) != 0)
                            {
                                // 保留边界所在行；没有白点的列不切割
                                if (y + 1 < feet_mask.rows)
                                {
                                    feet_mask.col(x).rowRange(y + 1, feet_mask.rows).setTo(0);
                                }
                                break;
                            }
                        }
                    }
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
