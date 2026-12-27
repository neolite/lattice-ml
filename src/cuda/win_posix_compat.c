#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>

__attribute__((constructor))
static void ink_win_binary_mode(void) {
    _set_fmode(_O_BINARY);
}

intptr_t pread(int fd, void *buf, size_t nbyte, int64_t offset) {
    if (_lseeki64(fd, offset, 0) < 0) return -1;
    unsigned int take = (nbyte > 16u * 1024u * 1024u) ? (16u * 1024u * 1024u) : (unsigned int)nbyte;
    return (intptr_t)_read(fd, buf, take);
}

int fcntl(int fd, int cmd, ...) {
    (void)fd; (void)cmd;
    return 0;
}
#endif
