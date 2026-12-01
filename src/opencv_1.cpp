#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>

// 图像左右侧的纵向 Sobel 响应，按行取平均。
cv::Mat profile(const cv::Mat &strip)
{
    cv::Mat smooth, gradient, rows;
    cv::GaussianBlur(strip.clone(), smooth, cv::Size(5, 5), 0);
    cv::Sobel(smooth, gradient, CV_32F, 0, 1, 3);
    cv::reduce(cv::abs(gradient), rows, 1, cv::REDUCE_AVG, CV_32F);
    return rows;
}

// 只负责剔除倒影：输入原图、HSV 和主体掩码，原地修改 mask。
// 主程序仍按原来的 HSV -> 轮廓 -> 去影 -> 轮廓流程处理。
void removeShadow(const cv::Mat &frame, const cv::Mat &hsv,
                  cv::Mat &mask, const cv::Rect &rect, cv::Mat &debug,
                  int floor_strength, int body_seed, int reflection_seed)
{
    int h = frame.rows, w = frame.cols;
    if (h < 20 || w < 10 || !cv::countNonZero(mask)) return;

    // 全身镜头有地面横线；特写镜头不需要分割脚部。
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    int side = std::max(1, static_cast<int>(w * 0.15));
    cv::Mat strength = (profile(gray.colRange(0, side)) +
                        profile(gray.colRange(w - side, w))) * 0.5;
    int lo = static_cast<int>(h * 0.60), hi = static_cast<int>(h * 0.80);
    double peak;
    cv::Point peak_pos;
    cv::minMaxLoc(strength.rowRange(lo, hi), nullptr, &peak, nullptr, &peak_pos);
    int seam = lo + peak_pos.y;
    int real_end = h * body_seed / 100;
    int refl_start = h * reflection_seed / 100;
    bool wide = peak >= floor_strength && rect.y + rect.height > real_end && seam < real_end;
    cv::putText(debug, cv::format("floor %.1f | %s", peak, wide ? "wide" : "close-up"),
                cv::Point(12, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 255), 2);
    if (!wide || refl_start <= real_end || refl_start >= h) return;

    // 分水岭标记：1 背景，2 主体，3 倒影，0 未知。
    int top = std::max(0, real_end - 8);
    int a = real_end - top, b = refl_start - top;
    cv::Mat roi = mask.rowRange(top, h);
    cv::Mat markers(roi.size(), CV_32SC1, cv::Scalar(1));
    markers.setTo(0, roi);
    markers.rowRange(0, a).setTo(2, roi.rowRange(0, a));
    markers.rowRange(b, roi.rows).setTo(3, roi.rowRange(b, roi.rows));
    if (!cv::countNonZero(markers == 2) || !cv::countNonZero(markers == 3)) return;

    cv::Mat dbg = debug.rowRange(top, h);
    dbg.setTo(cv::Scalar(0, 200, 0), markers == 2);
    dbg.setTo(cv::Scalar(255, 80, 0), markers == 3);

    // 与 Python 版相同：S、V、灰度三通道作为分水岭输入。
    cv::Mat sat, val, features;
    cv::extractChannel(hsv, sat, 1);
    cv::extractChannel(hsv, val, 2);
    std::vector<cv::Mat> channels = {
        sat.rowRange(top, h), val.rowRange(top, h), gray.rowRange(top, h)
    };
    cv::merge(channels, features);
    cv::GaussianBlur(features, features, cv::Size(3, 3), 0);
    cv::watershed(features, markers);

    cv::Mat boundaries;
    cv::bitwise_and(markers == -1, roi, boundaries);
    mask.rowRange(real_end, h).setTo(0, markers.rowRange(a, markers.rows) != 2);
    dbg.setTo(cv::Scalar(0, 0, 255), boundaries);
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

    // 调参：仅保留分水岭版的参数。
    int smin = 25, vmin = 20, close_radius = 2;
    int subtitle_s = 75; // 0 关闭字幕区域的独立处理
    int floor_strength = 30, body_seed = 90, reflection_seed = 95;
    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::namedWindow("Seeds and boundaries", cv::WINDOW_NORMAL);
    cv::resizeWindow("Video", 700, 650);
    cv::resizeWindow("Seeds and boundaries", 600, 600);
    cv::createTrackbar("S min", "Video", &smin, 255);
    cv::createTrackbar("V min", "Video", &vmin, 255);
    cv::createTrackbar("Subtitle S min", "Video", &subtitle_s, 255);
    cv::createTrackbar("Close radius", "Video", &close_radius, 8);
    cv::createTrackbar("Floor strength", "Video", &floor_strength, 100);
    cv::createTrackbar("Body seed %", "Video", &body_seed, 99);
    cv::createTrackbar("Reflection seed %", "Video", &reflection_seed, 99);

    // Space 暂停/继续，暂停期间也重新计算当前帧。
    cv::Mat frame;
    bool paused = false;
    if (!cap.read(frame)) return -1;

    // 转化
    while (true)
    {
        img = frame.clone();
        cv::cvtColor(img, hsv_img, cv::COLOR_BGR2HSV);
        cv::inRange(
            hsv_img,
            cv::Scalar(0, smin, vmin),
            cv::Scalar(45, 255, 255),
            mask);

        // 字幕位于左下角，仅在此区域提高饱和度下限。
        // 横向闭运算实测会把字幕连接到脚部，因此使用纵向闭运算。
        if (subtitle_s > 0)
        {
            int y0 = static_cast<int>(img.rows * 0.80);
            int y1 = static_cast<int>(img.rows * 0.96);
            int x1 = static_cast<int>(img.cols * 0.30);
            if (x1 > 0 && y1 > y0)
            {
                cv::Rect subtitle(0, y0, x1, y1 - y0);
                cv::Mat sub_mask;
                cv::inRange(hsv_img(subtitle),
                            cv::Scalar(0, std::max(smin, subtitle_s), vmin),
                            cv::Scalar(45, 255, 255), sub_mask);
                cv::Mat sub_kernel = cv::getStructuringElement(
                    cv::MORPH_RECT, cv::Size(3, 15));
                cv::morphologyEx(sub_mask, sub_mask, cv::MORPH_CLOSE, sub_kernel);
                cv::Mat target = mask(subtitle);
                sub_mask.copyTo(target);
            }
        }

        // 使用 Python 版的开闭运算，连接主体并过滤小噪点。
        cv::Mat kernel = cv::getStructuringElement(
            cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        if (close_radius > 0)
        {
            int d = 2 * close_radius + 1;
            kernel = cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(d, d));
            cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
        }

        // 轮廓：只保留最大外轮廓，与 Python 测试版一致。
        cv::findContours(
            mask,
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        int best = -1;
        double max_area = mask.total() * 0.01;
        for (int i = 0; i < static_cast<int>(contours.size()); i++)
        {
            double area = cv::contourArea(contours[i]);
            if (area > max_area)
            {
                max_area = area;
                best = i;
            }
        }

        cv::Mat debug = img.clone();
        mask.setTo(0);
        if (best >= 0)
        {
            cv::drawContours(mask, contours, best, cv::Scalar(255), cv::FILLED);
            cv::Rect rect = cv::boundingRect(contours[best]);

            // 原来的脚踝/V 通道/黑边检测都换成这一处调用。
            int body = std::max(81, std::min(97, body_seed));
            int reflection = std::max(body + 1, reflection_seed);
            removeShadow(img, hsv_img, mask, rect, debug,
                         floor_strength, body, reflection);
        }

        // 保留切割前的 contours，单独提取切割后的轮廓。
        std::vector<std::vector<cv::Point>> final_contours;
        cv::findContours(mask, final_contours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        int final_best = -1;
        double final_area = mask.total() * 0.01;
        for (int i = 0; i < static_cast<int>(final_contours.size()); i++)
        {
            double area = cv::contourArea(final_contours[i]);
            if (area > final_area)
            {
                final_area = area;
                final_best = i;
            }
        }
        if (final_best >= 0)
            cv::drawContours(img, final_contours, final_best,
                             cv::Scalar(0, 0, 255), 2);
        else if (best >= 0)
            cv::drawContours(img, contours, best,
                             cv::Scalar(0, 0, 255), 2);

        // 显示视频
        cv::imshow("Video", img);
        cv::imshow("Seeds and boundaries", debug);
        int key = cv::waitKey(16);
        if (key == 'q' || key == 27) break;
        if (key == ' ') paused = !paused;
        if (key == 'r')
        {
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
        else if ((!paused || key == 'n') && !cap.read(frame))
        {
            // 循环播放，避免调参时视频播完直接退出。
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
    }
    cap.release();
    cv::destroyWindow("Video");
    cv::destroyWindow("Seeds and boundaries");
    return 0;
}
