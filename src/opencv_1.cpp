#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <deque>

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

// 光流只辅助判断字幕区域的细小凸起，不删除整个静止区域。
void removeSubtitleByFlow(const cv::Mat &frame, const cv::Mat &previous,
                          cv::Mat &mask, double static_threshold)
{
    if (previous.empty() || previous.size() != frame.size()) return;
    int h = frame.rows, w = frame.cols;
    int y0 = int(h * 0.80), y1 = int(h * 0.96), x1 = int(w * 0.30);
    int ya = std::max(0, y0 - 40);
    int yb = std::min(h, y1 + 40);
    int xb = std::min(w, x1 + 60);
    if (x1 < 1 || y1 <= y0) return;
    cv::Rect region(0, y0, x1, y1 - y0);
    cv::Rect padded(0, ya, xb, yb - ya);
    cv::Mat current_gray, previous_gray, flow;
    cv::cvtColor(frame(padded), current_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(previous(padded), previous_gray, cv::COLOR_BGR2GRAY);
    // 当前帧到四帧前，位移对应当前帧像素位置。
    cv::calcOpticalFlowFarneback(current_gray, previous_gray, flow,
                               0.5, 3, 15, 3, 5, 1.2, 0);
    std::vector<cv::Mat> xy;
    cv::split(flow, xy);
    cv::Mat magnitude;
    cv::magnitude(xy[0], xy[1], magnitude);
    cv::Mat mag = magnitude(cv::Rect(0, y0 - ya, x1, y1 - y0));

    // 开运算产生的差集是待检查的细小凸起。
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

// 头部和地面交界分块处理，其余区域不变。
void repairRegions(const cv::Mat &frame, const cv::Mat &hsv, cv::Mat &mask,
                   int head_h, int head_s, int head_v, int head_percent,
                   int head_close, int right_h, int right_s, int right_v,
                   int right_hull, int seam_kernel, int seam_v, int floor_strength)
{
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(mask.clone(), cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (cs.empty()) return;
    int best = 0;
    for (int i = 1; i < static_cast<int>(cs.size()); ++i)
        if (cv::contourArea(cs[i]) > cv::contourArea(cs[best])) best = i;
    if (cv::contourArea(cs[best]) <= mask.total() * 0.01) return;
    cv::Rect rect = cv::boundingRect(cs[best]);
    int h = frame.rows, w = frame.cols;

    // 最大轮廓上部使用独立 HSV 参数，补回绿色眼睛边缘。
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
            // 特写镜头中，画面右眼缺少黄色外框，需要独立 HSV 和较大的邻域。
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
            // 头部局部闭运算：填补眼睛附近的轮廓缺口，保留圆滑外形。
            // 0 关闭，其他值转换为奇数核尺寸。
            if (head_close > 0)
            {
                int d = head_close | 1;
                cv::morphologyEx(repaired, repaired, cv::MORPH_CLOSE,
                    cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(d, d)),
                    cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
            }
            // 仅修补特写右眼附近的凸包缺口，不对整个身体做凸包。
            int eye_bottom = std::min(head.height, rect.y - head.y + rect.height / 4);
            if (closeup && right_hull > 0 && mid < head.width && eye_bottom > 0)
            {
                cv::Mat eye = repaired(cv::Rect(mid, 0, head.width - mid, eye_bottom));
                std::vector<std::vector<cv::Point>> eye_contours;
                cv::findContours(eye.clone(), eye_contours, cv::RETR_EXTERNAL,
                                 cv::CHAIN_APPROX_SIMPLE);
                if (!eye_contours.empty())
                {
                    int eye_best = 0;
                    for (int i = 1; i < static_cast<int>(eye_contours.size()); ++i)
                        if (cv::contourArea(eye_contours[i]) >
                            cv::contourArea(eye_contours[eye_best])) eye_best = i;
                    std::vector<cv::Point> hull;
                    cv::convexHull(eye_contours[eye_best], hull);
                    cv::Mat hull_mask = cv::Mat::zeros(eye.size(), CV_8UC1);
                    std::vector<std::vector<cv::Point>> hulls{hull};
                    cv::drawContours(hull_mask, hulls, 0, cv::Scalar(255), cv::FILLED);
                    int d = right_hull | 1;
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

    // 复用 Sobel 地面检测，仅在全身镜头处理横向黑线。
    if (seam_kernel <= 0 || h < 20 || w < 10 ||
        rect.y + rect.height <= h * 0.90) return;
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    int side = std::max(1, int(w * 0.15));
    cv::Mat strength = (profile(gray.colRange(0, side)) +
                        profile(gray.colRange(w - side, w))) * 0.5;
    int lo = int(h * 0.60), hi = int(h * 0.80);
    double peak;
    cv::Point pos;
    cv::minMaxLoc(strength.rowRange(lo, hi), nullptr, &peak, nullptr, &pos);
    if (peak < floor_strength) return;
    int seam = lo + pos.y;
    int a = std::max(0, seam - 25), b = std::min(h, seam + 26);
    int d = seam_kernel | 1;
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

        // 分块修补眼睛和地面黑线，继续原来的字幕光流与分水岭。
        repairRegions(img, hsv_img, mask, head_h, head_s, head_v,
                      head_percent, head_close, right_h, right_s, right_v,
                      right_hull, seam_kernel, seam_v, floor_strength);
        cv::imshow("Region controls", mask);
        cv::imshow("Right eye", mask);

        // 与四帧前比较；暂停调参时不更新历史帧。
        if (flow_enabled && history.size() == 4)
            removeSubtitleByFlow(frame, history.front(), mask, flow_static / 10.0);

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
                // 循环播放时清空历史，防止跨片段比较。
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
