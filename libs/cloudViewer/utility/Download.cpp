// ----------------------------------------------------------------------------
// -                        CloudViewer: www.cloudViewer.org                  -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2024 www.cloudViewer.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "cloudViewer/utility/Download.h"

// BoringSSL is currently compatible with OpenSSL 1.1.0
#define OPENSSL_API_COMPAT 10100
// clang-format off
// Must include openssl before curl to build on Windows.
#include <openssl/md5.h>

// https://stackoverflow.com/a/41873190/1255535
#ifdef _WIN32
#pragma comment(lib, "wldap32.lib")
#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "Ws2_32.lib")
#define USE_SSLEAY
#define USE_OPENSSL
#endif

#define CURL_STATICLIB

#include <curl/curl.h>
#include <curl/easy.h>
// clang-format on

#include <FileSystem.h>
#include <Logging.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>

#include "cloudViewer/data/Dataset.h"

namespace cloudViewer {
namespace utility {

std::string GetMD5(const std::string& file_path) {
    if (!utility::filesystem::FileExists(file_path)) {
        utility::LogError("{} does not exist.", file_path);
    }

    std::ifstream fp(file_path.c_str(), std::ios::in | std::ios::binary);

    if (!fp.good()) {
        std::ostringstream os;
        utility::LogError("Cannot open {}", file_path);
    }

    constexpr const std::size_t buffer_size{1 << 12};  // 4 KiB
    char buffer[buffer_size];
    unsigned char hash[MD5_DIGEST_LENGTH] = {0};

    MD5_CTX ctx;
    MD5_Init(&ctx);

    while (fp.good()) {
        fp.read(buffer, buffer_size);
        MD5_Update(&ctx, buffer, fp.gcount());
    }

    MD5_Final(hash, &ctx);
    fp.close();

    std::ostringstream os;
    os << std::hex << std::setfill('0');

    for (int i = 0; i < MD5_DIGEST_LENGTH; ++i) {
        os << std::setw(2) << static_cast<unsigned int>(hash[i]);
    }

    return os.str();
}

static size_t WriteDataCb(void* ptr, size_t size, size_t nmemb, FILE* stream) {
    size_t written;
    written = fwrite(ptr, size, nmemb, stream);
    return written;
}

std::string DownloadFromURL(const std::string& url,
                            const std::string& md5,
                            const std::string& download_dir) {
    // Sanity checks.
    if (md5.size() != MD5_DIGEST_LENGTH * 2) {
        utility::LogError("Invalid md5 length {}, expected to be {}.",
                          md5.size(), MD5_DIGEST_LENGTH * 2);
    }
    if (download_dir.empty()) {
        utility::LogError("download_dir cannot be empty.");
    }

    // Resolve path.
    const std::string file_name =
            utility::filesystem::GetFileNameWithoutDirectory(url);
    if (file_name.empty() || file_name == "." || file_name == ".." ||
        file_name.find_first_of("/\\") != std::string::npos ||
        file_name.find('\0') != std::string::npos) {
        utility::LogError("Invalid download file name.");
    }
    const std::string file_path = download_dir + "/" + file_name;
    if (!utility::filesystem::DirectoryExists(download_dir)) {
        utility::filesystem::MakeDirectoryHierarchy(download_dir);
    }

    // Check if the file exists.
    if (utility::filesystem::FileExists(file_path) &&
        GetMD5(file_path) == md5) {
        utility::LogInfo("{} exists and MD5 matches. Download skipped.",
                         file_path);
        return file_path;
    }

    // Always print URL to inform the user. If the download fails, the user
    // knows the URL.
    utility::LogInfo("Downloading {}", url);

    // Resolve the configured cache root once. Partial downloads must remain
    // direct children of it, including when a previous .part is a symlink.
    const auto download_root = std::filesystem::canonical(download_dir);
    const auto partial = download_root / (file_name + ".part");
    if (std::filesystem::is_symlink(std::filesystem::symlink_status(partial)) ||
        std::filesystem::weakly_canonical(partial).parent_path() !=
                download_root) {
        utility::LogError("Partial download escapes the download directory.");
    }
    const std::string part_path = partial.string();
    uintmax_t resume_offset = std::filesystem::exists(part_path)
                                      ? std::filesystem::file_size(part_path)
                                      : 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        CURL* curl = curl_easy_init();
        if (!curl) {
            utility::LogError("Failed to initialize CURL.");
        }
        FILE* fp = fopen(part_path.c_str(), resume_offset > 0 ? "ab" : "wb");
        if (!fp) {
            curl_easy_cleanup(curl);
            utility::LogError("Failed to open file {}.", part_path);
        }
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, false);
        curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, false);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteDataCb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
        if (resume_offset > 0) {
            curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE,
                             static_cast<curl_off_t>(resume_offset));
        }
        const CURLcode res = curl_easy_perform(curl);
        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
        curl_easy_cleanup(curl);
        const int close_status = fclose(fp);

        if (resume_offset > 0 && (http_code == 416 || http_code == 200)) {
            std::filesystem::remove(part_path);
            resume_offset = 0;
            continue;
        }
        if (res == CURLE_OK && http_code >= 400) {
            // An HTTP error body is not a resumable asset fragment.
            std::filesystem::remove(part_path);
            utility::LogError("Download failed with HTTP status {}.",
                              http_code);
        }
        if (res != CURLE_OK) {
            utility::LogError("Download failed with error code: {}.",
                              curl_easy_strerror(res));
        }
        if (close_status != 0) {
            utility::LogError("Failed to write file {}.", part_path);
        }
        const std::string actual_md5 = GetMD5(part_path);
        if (actual_md5 != md5) {
            std::filesystem::remove(part_path);
            utility::LogError(
                    "MD5 mismatch for {}.\n- Expected: {}\n- Actual  : {}",
                    file_path, md5, actual_md5);
        }
#ifdef _WIN32
        // Windows rename does not replace an existing destination.
        std::filesystem::remove(file_path);
#endif
        std::filesystem::rename(part_path, file_path);
        utility::LogInfo("Downloaded to {}", file_path);
        return file_path;
    }

    return file_path;
}

std::string DownloadFromMirrors(const std::vector<std::string>& mirrors,
                                const std::string& md5,
                                const std::string& download_dir) {
    // All file names must be the same in mirrors.
    if (mirrors.empty()) {
        utility::LogError("No mirror URLs provided.");
    }
    const std::string file_name =
            utility::filesystem::GetFileNameWithoutDirectory(mirrors[0]);
    for (const std::string& url : mirrors) {
        if (utility::filesystem::GetFileNameWithoutDirectory(url) !=
            file_name) {
            utility::LogError("File name mismatch in mirrors {}.", mirrors);
        }
    }

    // CI runners occasionally receive transient bad responses (HTTP error
    // pages, connection resets) that surface as download failures; retry
    // each mirror a few times before moving on to the next one.
    constexpr int kMaxAttemptsPerMirror = 3;

    for (const std::string& url : mirrors) {
        for (int attempt = 1; attempt <= kMaxAttemptsPerMirror; ++attempt) {
            try {
                return DownloadFromURL(url, md5, download_dir);
            } catch (const std::exception& ex) {
                utility::LogWarning(
                        "Failed to download from {}. Exception {}. (attempt "
                        "{}/{})",
                        url, ex.what(), attempt, kMaxAttemptsPerMirror);
                if (attempt < kMaxAttemptsPerMirror) {
                    std::this_thread::sleep_for(std::chrono::seconds(attempt));
                }
            }
        }
    }

    utility::LogError("Downloading failed from available mirrors.");
}

}  // namespace utility
}  // namespace cloudViewer
