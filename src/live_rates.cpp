#include "nc_live_rates.h"

#include <charconv>
#include <ostream>
#include <system_error>

namespace nc {

void LiveRates::write_json(std::ostream& out, double decode, double prefill) {
    const auto write_double = [&out](double value) {
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
        if (result.ec == std::errc()) out.write(buffer, result.ptr - buffer);
        else out << '0';
    };
    out << ",\"decode_tokens_per_second\":";
    write_double(decode);
    out << ",\"prefill_tokens_per_second\":";
    write_double(prefill);
}

} // namespace nc
