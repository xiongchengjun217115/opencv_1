#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <vector>

// 与实际测试的 Python 版保持一致：HSV + 形态学 + Sobel + 分水岭。
cv::Mat kernel(int w, int h)
{
    return cv::getStructuringElement(cv::MORPH_RECT, cv::Size(w, h));
}

cv::Mat largest(const cv::Mat &mask)
{
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat out = cv::Mat::zeros(mask.size(), CV_8UC1);
    if (contours.empty()) return out;
    int best = 0;
    for (int i = 1; i < static_cast<int>(contours.size()); ++i)
        if (cv::contourArea(contours[i]) > cv::contourArea(contours[best])) best = i;
    if (cv::contourArea(contours[best]) > mask.total() * 0.01)
        cv::drawContours(out, contours, best, cv::Scalar(255), cv::FILLED);
    return out;
}

cv::Mat outline(const cv::Mat &frame, const cv::Mat &mask)
{
    cv::Mat out = frame.clone();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (!contours.empty())
    {
        int best = 0;
        for (int i = 1; i < static_cast<int>(contours.size()); ++i)
            if (cv::contourArea(contours[i]) > cv::contourArea(contours[best])) best = i;
        cv::drawContours(out, contours, best, cv::Scalar(0, 0, 255), 2);
    }
    return out;
}

// 图像左右侧的纵向 Sobel 响应，按行取平均。
cv::Mat profile(const cv::Mat &strip)
{
    cv::Mat smooth, gradient, rows;
    cv::GaussianBlur(strip.clone(), smooth, cv::Size(5, 5), 0);
    cv::Sobel(smooth, gradient, CV_32F, 0, 1, 3);
    cv::reduce(cv::abs(gradient), rows, 1, cv::REDUCE_AVG, CV_32F);
    return rows;
}

void process(const cv::Mat &frame, cv::Mat &result, cv::Mat &debug,
             int s_min, int v_min, int close_radius, int floor_strength,
             int body_seed, int reflection_seed)
{
    int h = frame.rows, w = frame.cols;
    cv::Mat hsv, mask;
    cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0, s_min, v_min), cv::Scalar(45, 255, 255), mask);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel(3, 3));
    if (close_radius)
    {
        int d = 2 * close_radius + 1;
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel(d, d));
    }
    mask = largest(mask);
    cv::Mat body = mask.clone();
    debug = frame.clone();
    result = outline(frame, body);
    if (!cv::countNonZero(mask) || h < 20 || w < 10) return;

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
    cv::Rect rect = cv::boundingRect(mask);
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

    body.rowRange(real_end, h).setTo(0, markers.rowRange(a, markers.rows) != 2);
    body = largest(body);
    if (!cv::countNonZero(body)) body = mask.clone();
    cv::Mat boundaries;
    cv::bitwise_and(markers == -1, roi, boundaries);
    dbg.setTo(cv::Scalar(0, 0, 255), boundaries);
    result = outline(frame, body);
}

void trackbar(const char *name, const char *window, int value, int maximum)
{
    cv::createTrackbar(name, window, nullptr, maximum);
    cv::setTrackbarPos(name, window, value);
}

int main(int argc, char **argv)
{
    cv::setNumThreads(2);
    cv::VideoCapture cap(argc > 1 ? argv[1] : "./docs/homework.mp4");
    cv::Mat frame;
    if (!cap.isOpened() || !cap.read(frame))
    {
        std::cerr << "Failed to open video" << std::endl;
        return 1;
    }

    const char *win = "Watershed result";
    const char *debug_win = "Seeds and boundaries";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::namedWindow(debug_win, cv::WINDOW_NORMAL);
    cv::resizeWindow(win, 700, 650);
    cv::resizeWindow(debug_win, 600, 600);
    cv::moveWindow(win, 0, 40);
    cv::moveWindow(debug_win, 710, 40);
    trackbar("S min", win, 25, 255);
    trackbar("V min", win, 20, 255);
    trackbar("Close radius", win, 2, 8);
    trackbar("Floor strength", win, 30, 100);
    trackbar("Body seed %", win, 90, 99);
    trackbar("Reflection seed %", win, 95, 99);

    bool paused = false;
    while (true)
    {
        int s = cv::getTrackbarPos("S min", win);
        int v = cv::getTrackbarPos("V min", win);
        int r = cv::getTrackbarPos("Close radius", win);
        int floor = cv::getTrackbarPos("Floor strength", win);
        int body = std::max(81, std::min(97, cv::getTrackbarPos("Body seed %", win)));
        int refl = std::max(body + 1, cv::getTrackbarPos("Reflection seed %", win));
        cv::Mat result, debug;
        process(frame, result, debug, s, v, r, floor, body, refl);
        cv::imshow(win, result);
        cv::imshow(debug_win, debug);
        int key = cv::waitKey(15) & 255;
        if (key == 'q' || key == 27) break;
        if (key == ' ') paused = !paused;
        if (key == 'r')
        {
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
        else if (!paused || key == 'n')
        {
            if (!cap.read(frame))
            {
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                if (!cap.read(frame)) break;
            }
        }
    }
    cap.release();
    cv::destroyAllWindows();
    return 0;
}
