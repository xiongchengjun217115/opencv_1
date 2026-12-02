#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <deque>

// Sobel 边缘检测
cv::Mat profile(const cv::Mat &strip)
{
    cv::Mat smooth, gradient, rows;
    cv::GaussianBlur(strip.clone(), smooth, cv::Size(5, 5), 0);
    cv::Sobel(smooth, gradient, CV_32F, 0, 1, 3);
    cv::reduce(cv::abs(gradient), rows, 1, cv::REDUCE_AVG, CV_32F);
    return rows;
}

// 分水岭算法
void removeShadow(cv::Mat &gray, cv::Mat &hsv, cv::Mat &mask,
                  cv::Rect rect, cv::Mat &debug, int seam, double peak,
                  int floor_strength, int body_seed, int reflection_seed)
{
    int h = mask.rows;
    int real_end = h * body_seed / 100;
    int refl_start = h * reflection_seed / 100;
    bool wide = peak >= floor_strength && rect.y + rect.height > real_end && seam < real_end;
    cv::putText(debug, cv::format("floor %.1f | %s", peak, wide ? "wide" : "close-up"),
                cv::Point(12, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 255), 2);
    if (!wide) return;

    // 分水岭标记：1 背景，2 主体，3 倒影，0 未知。
    int top = real_end - 8;
    int a = real_end - top;
    int b = refl_start - top;
    cv::Mat roi = mask.rowRange(top, h);
    cv::Mat markers(roi.size(), CV_32SC1, cv::Scalar(1));
    markers.setTo(0, roi);
    markers.rowRange(0, a).setTo(2, roi.rowRange(0, a));
    markers.rowRange(b, roi.rows).setTo(3, roi.rowRange(b, roi.rows));
    if (!cv::countNonZero(markers == 2) || !cv::countNonZero(markers == 3)) return;

    cv::Mat dbg = debug.rowRange(top, h);
    dbg.setTo(cv::Scalar(0, 200, 0), markers == 2);
    dbg.setTo(cv::Scalar(255, 80, 0), markers == 3);

    // S、V、灰度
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

// 稠密光流
void removeSubtitleByFlow(const cv::Mat &frame, const cv::Mat &previous,
                          cv::Mat &mask, double static_threshold)
{
    int h = frame.rows, w = frame.cols;
    int y0 = int(h * 0.80), y1 = int(h * 0.96), x1 = int(w * 0.30);
    int ya = std::max(0, y0 - 40);
    int yb = std::min(h, y1 + 40);
    int xb = std::min(w, x1 + 60);
    cv::Rect region(0, y0, x1, y1 - y0);
    cv::Rect padded(0, ya, xb, yb - ya);
    cv::Mat current_gray, previous_gray, flow;
    cv::cvtColor(frame(padded), current_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(previous(padded), previous_gray, cv::COLOR_BGR2GRAY);
    // 计算光流
    cv::calcOpticalFlowFarneback(current_gray, previous_gray, flow,
                               0.5, 3, 15, 3, 5, 1.2, 0);
    std::vector<cv::Mat> xy;
    cv::split(flow, xy);
    cv::Mat magnitude;
    cv::magnitude(xy[0], xy[1], magnitude);
    cv::Mat mag = magnitude(cv::Rect(0, y0 - ya, x1, y1 - y0));

    // 开运算去除凸起
    cv::Mat opened, candidate;
    cv::morphologyEx(mask, opened, cv::MORPH_OPEN,
                    cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 31)));
    cv::subtract(mask(region), opened(region), candidate);
    cv::Mat moving = mag > 2.0;
    cv::dilate(moving, moving,
               cv::getStructuringElement(cv::MORPH_RECT, cv::Size(41, 41)));
    cv::Mat stationary = mag < static_threshold;
    cv::Mat remove;
    cv::bitwise_and(candidate, stationary, remove);
    cv::bitwise_and(remove, moving, remove);
    cv::Mat target = mask(region);
    target.setTo(0, remove);
}

// 头部和地面分块处理
void repairRegions(const cv::Mat &frame, const cv::Mat &hsv, cv::Mat &mask,
                   int head_h, int head_s, int head_v, int head_percent,
                   int head_close, int right_h, int right_s, int right_v,
                   int right_hull, int seam_kernel, int seam_v,
                   int floor_strength, int seam, double peak)
{
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(mask, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (cs.empty()) return;
    int best = 0;
    for (int i = 1; i < cs.size(); i++)
        if (cv::contourArea(cs[i]) > cv::contourArea(cs[best])) best = i;
    if (cv::contourArea(cs[best]) <= mask.total() * 0.01) return;
    cv::Rect rect = cv::boundingRect(cs[best]);
    int h = frame.rows, w = frame.cols;

    // 头部 HSV
    if (head_percent > 0)
    {
        int x0 = std::max(0, rect.x - 12);
        int x1 = std::min(w, rect.x + rect.width + 12);
        int y0 = std::max(0, rect.y - 12);
        int y1 = std::min(h, rect.y + rect.height * head_percent / 100);
        if (x1 > x0 && y1 > y0)
        {
            cv::Rect head(x0, y0, x1 - x0, y1 - y0);
            cv::Mat target = mask(head);
            cv::Mat nearby, head_mask;
            cv::dilate(target.clone(), nearby, cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(25, 25)));
            cv::inRange(hsv(head), cv::Scalar(0, head_s, head_v),
                        cv::Scalar(head_h, 255, 255), head_mask);
            cv::bitwise_and(head_mask, nearby, head_mask);
            // 特写右眼 HSV
            bool closeup = rect.width > w * 0.55 && rect.y + rect.height > h * 0.98;
            int mid = std::max(0, std::min(head.width, rect.x + rect.width / 2 - head.x));
            if (closeup && mid < head.width)
            {
                cv::Mat right_nearby, right_mask;
                cv::dilate(target.clone(), right_nearby, cv::getStructuringElement(
                    cv::MORPH_ELLIPSE, cv::Size(61, 61)));
                cv::inRange(hsv(head), cv::Scalar(0, right_s, right_v),
                            cv::Scalar(right_h, 255, 255), right_mask);
                cv::bitwise_and(right_mask, right_nearby, right_mask);
                cv::Mat right_target = head_mask.colRange(mid, head.width);
                cv::bitwise_or(right_target, right_mask.colRange(mid, head.width),
                               right_target);
            }
            cv::bitwise_or(target, head_mask, target);
            cv::Mat repaired;
            cv::morphologyEx(target.clone(), repaired, cv::MORPH_CLOSE,
                cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
            // 闭运算
            if (head_close > 0)
            {
                int d = 2 * (head_close / 2) + 1;
                cv::morphologyEx(repaired, repaired, cv::MORPH_CLOSE,
                    cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(d, d)),
                    cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
            }
            // 凸包
            int eye_bottom = std::min(head.height, rect.y - head.y + rect.height / 4);
            if (closeup && right_hull > 0 && mid < head.width && eye_bottom > 0)
            {
                cv::Mat eye = repaired(cv::Rect(mid, 0, head.width - mid, eye_bottom));
                std::vector<std::vector<cv::Point>> eye_contours;
                cv::findContours(eye, eye_contours, cv::RETR_EXTERNAL,
                                 cv::CHAIN_APPROX_SIMPLE);
                if (!eye_contours.empty())
                {
                    int eye_best = 0;
                    for (int i = 1; i < eye_contours.size(); i++)
                        if (cv::contourArea(eye_contours[i]) >
                            cv::contourArea(eye_contours[eye_best])) eye_best = i;
                    std::vector<cv::Point> hull;
                    cv::convexHull(eye_contours[eye_best], hull);
                    cv::Mat hull_mask = cv::Mat::zeros(eye.size(), CV_8UC1);
                    std::vector<std::vector<cv::Point>> hulls{hull};
                    cv::drawContours(hull_mask, hulls, 0, cv::Scalar(255), cv::FILLED);
                    int d = 2 * (right_hull / 2) + 1;
                    cv::Mat local;
                    cv::dilate(eye.clone(), local, cv::getStructuringElement(
                        cv::MORPH_ELLIPSE, cv::Size(d, d)));
                    cv::bitwise_and(hull_mask, local, hull_mask);
                    cv::bitwise_or(eye, hull_mask, eye);
                }
            }
            repaired.copyTo(target);
        }
    }

    // 地面黑线
    if (seam_kernel == 0 || rect.y + rect.height <= h * 0.90 ||
        peak < floor_strength) return;
    int a = std::max(0, seam - 25), b = std::min(h, seam + 26);
    int d = 2 * (seam_kernel / 2) + 1;
    cv::Mat opened, closed;
    cv::Mat vertical = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(1, d));
    cv::morphologyEx(mask, opened, cv::MORPH_OPEN, vertical);
    cv::morphologyEx(opened, closed, cv::MORPH_CLOSE, vertical);
    cv::Mat value, dark;
    cv::extractChannel(hsv.rowRange(a, b), value, 2);
    cv::compare(value, cv::Scalar(seam_v), dark, cv::CMP_LT);
    cv::Mat target = mask.rowRange(a, b);
    closed.rowRange(a, b).copyTo(target, dark);
}

int main()
{
    // 创建
    cv::Mat img;
    cv::Mat gray_img;
    cv::Mat hsv_img;
    cv::Mat mask;
    std::vector<std::vector<cv::Point>> contours;

    // 创建视频
    cv::VideoCapture cap("./docs/homework.mp4");
    if (!cap.isOpened())
    {
        std::cout << "Failed to open video" << std::endl;
        return -1;
    }

    // 调参
    int smin = 25, vmin = 20, close_radius = 2;
    int subtitle_s = 75; // 0 关闭字幕区域的独立处理
    int flow_enabled = 1, flow_static = 8;
    int head_h = 85, head_s = 25, head_v = 10, head_percent = 40;
    int head_close = 9;
    int right_h = 95, right_s = 12, right_v = 3, right_hull = 25;
    int seam_kernel = 21, seam_v = 100;
    int floor_strength = 30, body_seed = 90, reflection_seed = 95;
    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::namedWindow("Seeds and boundaries", cv::WINDOW_NORMAL);
    cv::namedWindow("Region controls", cv::WINDOW_NORMAL);
    cv::resizeWindow("Region controls", 420, 300);
    cv::resizeWindow("Video", 700, 650);
    cv::resizeWindow("Seeds and boundaries", 600, 600);
    cv::createTrackbar("S min", "Video", &smin, 255);
    cv::createTrackbar("V min", "Video", &vmin, 255);
    cv::createTrackbar("Subtitle S min", "Video", &subtitle_s, 255);
    cv::createTrackbar("Subtitle flow", "Video", &flow_enabled, 1);
    cv::createTrackbar("Static x10", "Video", &flow_static, 30);
    cv::createTrackbar("Close radius", "Video", &close_radius, 8);
    cv::createTrackbar("Floor strength", "Video", &floor_strength, 100);
    cv::createTrackbar("Body seed %", "Video", &body_seed, 99);
    cv::createTrackbar("Reflection seed %", "Video", &reflection_seed, 99);
    cv::createTrackbar("Head H max", "Region controls", &head_h, 179);
    cv::createTrackbar("Head S min", "Region controls", &head_s, 255);
    cv::createTrackbar("Head V min", "Region controls", &head_v, 255);
    cv::createTrackbar("Head height %", "Region controls", &head_percent, 65);
    cv::createTrackbar("Head close", "Region controls", &head_close, 41);
    cv::namedWindow("Right eye", cv::WINDOW_NORMAL);
    cv::resizeWindow("Right eye", 420, 180);
    cv::createTrackbar("Right H max", "Right eye", &right_h, 179);
    cv::createTrackbar("Right S min", "Right eye", &right_s, 255);
    cv::createTrackbar("Right V min", "Right eye", &right_v, 255);
    cv::createTrackbar("Right hull", "Right eye", &right_hull, 61);
    cv::createTrackbar("Seam kernel", "Region controls", &seam_kernel, 61);
    cv::createTrackbar("Seam V max", "Region controls", &seam_v, 255);

    // Space 暂停/继续，暂停期间也重新计算当前帧。
    cv::Mat frame;
    bool paused = false;
    std::deque<cv::Mat> history;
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

        // 字幕区域
        if (subtitle_s > 0)
        {
            int y0 = int(img.rows * 0.80);
            int y1 = int(img.rows * 0.96);
            int x1 = int(img.cols * 0.30);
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

        // 开运算和闭运算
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

        // Sobel 检测地面横线
        cv::cvtColor(img, gray_img, cv::COLOR_BGR2GRAY);
        int side = img.cols * 0.15;
        cv::Mat left_gradient = profile(gray_img.colRange(0, side));
        cv::Mat right_gradient = profile(gray_img.colRange(img.cols - side, img.cols));
        cv::Mat gradient = (left_gradient + right_gradient) * 0.5;
        int lo = img.rows * 0.60;
        int hi = img.rows * 0.80;
        double peak;
        cv::Point pos;
        cv::minMaxLoc(gradient.rowRange(lo, hi), nullptr, &peak, nullptr, &pos);
        int seam = lo + pos.y;

        // 头部和地面
        repairRegions(img, hsv_img, mask, head_h, head_s, head_v,
                      head_percent, head_close, right_h, right_s, right_v,
                      right_hull, seam_kernel, seam_v, floor_strength, seam, peak);
        cv::imshow("Region controls", mask);
        cv::imshow("Right eye", mask);

        // 光流
        if (flow_enabled && history.size() == 4)
            removeSubtitleByFlow(frame, history.front(), mask, flow_static / 10.0);

        // 轮廓
        cv::findContours(
            mask,
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        int best = -1;
        double max_area = mask.total() * 0.01;
        for (int i = 0; i < contours.size(); i++)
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

            // 分水岭
            int body = std::max(81, std::min(97, body_seed));
            int reflection = std::max(body + 1, reflection_seed);
            removeShadow(gray_img, hsv_img, mask, rect, debug, seam, peak,
                         floor_strength, body, reflection);
        }

        // 绘制轮廓
        std::vector<std::vector<cv::Point>> final_contours;
        cv::findContours(mask, final_contours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        int final_best = -1;
        double final_area = mask.total() * 0.01;
        for (int i = 0; i < final_contours.size(); i++)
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
            history.clear();
            cap.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!cap.read(frame)) break;
        }
        else if (!paused || key == 'n')
        {
            history.push_back(frame.clone());
            if (history.size() > 4) history.pop_front();
            if (!cap.read(frame))
            {
                // 循环播放
                history.clear();
                cap.set(cv::CAP_PROP_POS_FRAMES, 0);
                if (!cap.read(frame)) break;
            }
        }
    }
    cap.release();
    cv::destroyWindow("Video");
    cv::destroyWindow("Seeds and boundaries");
    cv::destroyWindow("Region controls");
    cv::destroyWindow("Right eye");
    return 0;
}
