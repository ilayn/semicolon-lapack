/**
 * @file xerbla.c
 * @brief XERBLA is an error handler for the LAPACK routines.
 */

// xerbla.c
// Error handler for LAPACK routines

#include <stdio.h>
#include "semicolon_lapack_auxiliary.h"

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define XERBLA_WEAK __attribute__((weak))
#else
#define XERBLA_WEAK
#endif

xerbla_handler_t xerbla_override = NULL;

/**
 * XERBLA is an error handler for the LAPACK routines.
 * It is called by an LAPACK routine if an input parameter has an
 * invalid value. The message
 * @rst
 * .. code-block:: text
 *
 *      ** On entry to <srname> parameter number <info> had an illegal value
 * @endrst
 * is printed to `stderr` and control returns to the calling routine.
 *
 * Users can replace the default handler by setting `xerbla_override` to a
 * function of type `xerbla_handler_t`; XERBLA then calls it with `srname`
 * and `info` instead of printing the message. In GCC and Clang builds other
 * than Windows, XERBLA is a weak symbol, so a user-supplied `xerbla` linked
 * into the program replaces it.
 *
 * @param[in]     srname The name of the routine which called XERBLA.
 * @param[in]     info   The position of the invalid parameter in the parameter list
 *                       of the calling routine.
 */
XERBLA_WEAK void xerbla(const char *srname, INT info) {
    if (xerbla_override) {
        xerbla_override(srname, info);
        return;
    }
    fprintf(stderr, " ** On entry to %s parameter number %d had an illegal value\n",
            srname, info);
}
